#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Transforms/Passes.h" // createInlinerPass

#include "ascend/include/AutoBlockify/Passes.h"
#include "ascend/include/AutoBlockifyV1/Passes.h"
#include "ascend/include/BlockAuto/Analysis.h"
#ifdef TRITON_ASCEND_ENABLE_PROTON
#include "ascend/include/ProtonToHIVM/Passes.h"
#endif
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/DiscreteMaskAccessConversion/Passes.h"
#include "ascend/include/TTIRLayoutMerge/Passes.h"
#include "ascend/include/TritonControlFlowOpt/Passes.h"
#include "ascend/include/TritonToAnnotation/Passes.h"
#include "ascend/include/TritonToGraph/BlockBatching/BatchOpRegistry.h"
#include "ascend/include/TritonToGraph/BlockBatching/BatchRequest.h"
#include "ascend/include/TritonToGraph/BlockBatching/MemoryModels.h"
#include "ascend/include/TritonToGraph/BlockBatching/ReductionModels.h"
#include "ascend/include/TritonToGraph/GraphOptimization.h"
#include "ascend/include/TritonToGraph/LayoutMemoryOptimization.h"
#include "ascend/include/TritonToGraph/Passes.h"
#include "ascend/include/TritonToHFusion/Passes.h"
#include "ascend/include/TritonToHIVM/Passes.h"
#include "ascend/include/TritonToLLVM/Passes.h"
#include "ascend/include/TritonToLinalg/Passes.h"
#include "ascend/include/TritonToLinalg/TLAToLinalgPass.h"
#include "ascend/include/TritonToStructured/Passes.h"
#include "ascend/include/TritonToUnstructure/Passes.h"

#include "ascend/include/DynamicCVPipeline/AnalyzeDataFlow.h"
#include "ascend/include/DynamicCVPipeline/Common/BufferCountManager.h"
#include "ascend/include/DynamicCVPipeline/Common/LoopScheduleAttrs.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/Passes.h"

#include "ir.h" // TritonOpBuilder
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <limits>
#include <string>

#if TRITON_ASCEND_HAS_INPROC_COSTMODEL
#include "AscendModel/Analysis/HardwareConfig.h"
#include "AscendModel/IR/AscendModelDialect.h"
#include "AscendModel/Transforms/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#endif

namespace py = pybind11;
using namespace mlir;

void init_triton_ascend_passes_ttir(py::module &&m) {
#ifdef TRITON_ASCEND_ENABLE_PROTON
  m.def("add_assign_ascend_proton_scope_ids", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::proton::createAssignAscendProtonScopeIdsPass());
  });
  m.def("add_lower_ascend_proton_to_hivm",
        [](mlir::PassManager &pm, int32_t bufferSize) {
          pm.addPass(mlir::triton::proton::createLowerAscendProtonToHIVMPass(
              bufferSize));
        });
#endif

  m.def("block_batching_registry", []() {
    py::list result;
    for (const auto &descriptor : mlir::triton::cfg::getBatchOpRegistry()) {
      py::dict row;
      row["op_name"] = descriptor.name.str();
      row["spec_level"] = std::string(1, descriptor.specLevel);
      row["implementation"] =
          descriptor.implemented
              ? "supported"
              : (descriptor.specLevel == 'R' ? "rejected" : "deferred");
      row["model"] =
          mlir::triton::cfg::getBatchModelName(descriptor.model).str();
      row["attribute_policy"] =
          mlir::triton::cfg::getBatchAttributePolicyName(descriptor.attributes)
              .str();
      row["inactive_input_policy"] =
          mlir::triton::cfg::getBatchInactivePolicyName(
              descriptor.inactiveInputs)
              .str();
      row["implementation_version"] =
          mlir::triton::cfg::kBatchImplementationVersion;
      row["type_scope"] =
          "scalar/static-ranked; f16,bf16,f32,i1,i32,i64; default encoding";
      result.append(row);
    }
    return result;
  });
  m.def("block_batching_has_dynamic_contiguous_copy",
        &mlir::triton::cfg::hasBatchDynamicContiguousCopy);
  m.def("lower_block_batching_scans", &mlir::triton::cfg::lowerBatchLaneScans);
  m.def("clear_block_batching_owner", [](mlir::ModuleOp module) {
    auto owner =
        module->getAttrOfType<mlir::StringAttr>("hacc.block_mapping_owner");
    if (!owner || owner.getValue() != "block_batching")
      return false;
    module.walk([](mlir::Operation *op) {
      op->removeAttr("hacc.block_mapping_owner");
      op->removeAttr("hacc.batch_effect_order_verified");
    });
    return true;
  });
  m.def(
      "rewrite_block_batching",
      [](mlir::ModuleOp module, py::object factorObject, py::object axisObject,
         std::string layoutPolicy, py::object cvObject,
         py::object batchObject) {
        if (!PyBool_Check(cvObject.ptr()))
          throw py::value_error("block batching cv must be bool");
        bool cv = cvObject.cast<bool>();
        if (!batchObject.is_none() && !PyBool_Check(batchObject.ptr()))
          throw py::value_error(
              "block batching cv batch matmul must be bool or None");
        std::optional<bool> cvBatchMatmul;
        if (!batchObject.is_none())
          cvBatchMatmul = batchObject.cast<bool>();
        if (cvBatchMatmul.value_or(true) && !cv)
          throw py::value_error("batch matmul requires CV opt-in");
        if (!PyLong_CheckExact(factorObject.ptr()) ||
            !PyLong_CheckExact(axisObject.ptr()))
          throw py::value_error(
              "block batching factor and axis must be integers (not bool)");
        int64_t factor = factorObject.cast<int64_t>();
        int64_t axisValue = axisObject.cast<int64_t>();
        if (factor <= 0 || axisValue < -1 || axisValue > 2)
          throw py::value_error("invalid block batching factor or axis");
        int32_t axis = static_cast<int32_t>(axisValue);
        if (layoutPolicy != "auto" && layoutPolicy != "semantic_only")
          throw py::value_error("invalid block batching layout policy");
        auto result = mlir::triton::cfg::rewriteBlockBatching(
            module,
            {factor, axis, layoutPolicy == "semantic_only", cv, cvBatchMatmul});
        if (mlir::failed(result))
          throw std::runtime_error(
              "block batching rewrite failed verification");
        py::dict report;
        report["report_version"] = 1;
        report["compile_status"] = result->status;
        report["reason"] = result->reason;
        report["location"] = result->location;
        report["operation"] = result->operation;
        report["context"] = result->context;
        report["implementation_version"] =
            mlir::triton::cfg::kBatchImplementationVersion;
        report["requested_factor"] = factor;
        report["requested_axis"] = axis;
        report["selected_axis"] = result->selectedAxis;
        report["lane_width"] = result->laneWidth;
        report["guard_json"] = result->guardJSON;
        report["layout_json"] = result->layoutJSON;
        report["computation_json"] = result->computationJSON;
        report["operations"] = result->operations;
        report["cv_mode"] = result->cvMode;
        report["cv_lowering"] = result->cvLowering;
        report["vv_lowering"] = result->vvLowering;
        report["structured_masks"] = result->structuredMasks;
        report["tail_policy"] = cv ? "full_groups_only" : "masked";
        return report;
      },
      py::arg("module"), py::arg("factor"), py::arg("axis"),
      py::arg("layout_policy") = "auto", py::arg("cv") = false,
      py::arg("cv_batch_matmul") = false);
  m.def(
      "analyze_block_batching",
      [](mlir::ModuleOp module, py::object factor, py::object axis,
         py::object cv) {
        if (!PyBool_Check(cv.ptr()))
          throw py::value_error("block batching cv must be bool");
        if (!PyLong_CheckExact(factor.ptr()) || !PyLong_CheckExact(axis.ptr()))
          throw py::value_error(
              "block batching factor and axis must be integers (not bool)");
        const auto factorValue = factor.cast<int64_t>();
        const auto axisValue = axis.cast<int64_t>();
        if (factorValue <= 0 || axisValue < -1 || axisValue > 2)
          throw py::value_error("invalid block batching factor or axis");
        mlir::triton::cfg::BatchRequest request{factorValue,
                                                static_cast<int32_t>(axisValue),
                                                true, cv.cast<bool>()};
        auto report = mlir::triton::cfg::analyzeBlockBatching(module, request);
        if (mlir::failed(report))
          throw py::value_error("invalid block batching request");
        py::dict result;
        result["report_version"] = 1;
        result["compile_status"] = report->status;
        result["requested_factor"] = factorValue;
        result["requested_axis"] = axisValue;
        result["applied_factor"] = 1;
        result["owner"] = "none";
        result["reason"] = report->reason;
        result["location"] = report->location;
        result["operation"] = report->operation;
        result["context"] = report->context;
        result["layout_json"] = report->layoutJSON;
        result["computation_json"] = report->computationJSON;
        result["implementation_version"] =
            mlir::triton::cfg::kBatchImplementationVersion;
        result["operations"] = report->operations;
        return result;
      },
      py::arg("module"), py::arg("factor"), py::arg("axis"),
      py::arg("cv") = false);
  m.def("add_auto_blockify", [](mlir::PassManager &pm, int autoBlockifySize) {
    AutoBlockifyOptions opts;
    opts.autoBlockifySize = autoBlockifySize;
    pm.addPass(mlir::triton::createAutoBlockifyPass(opts));
  });
  m.def("add_ttir_layout_merge", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createTTIRLayoutMergePass());
  });
  m.def("add_auto_blockify_v1", [](mlir::PassManager &pm,
                                   int physicalVectorCoreCount,
                                   int superBlockFactor) {
    if (physicalVectorCoreCount <= 0)
      throw py::value_error(
          "physical_vector_core_count must be greater than zero");
    if (superBlockFactor <= 0)
      throw py::value_error("super_block_factor must be greater than zero");
    TAAutoBlockifyV1Options opts;
    opts.physicalVectorCoreCount = physicalVectorCoreCount;
    opts.superBlockFactor = superBlockFactor;
    pm.addNestedPass<mlir::triton::FuncOp>(
        mlir::triton::createTAAutoBlockifyV1Pass(opts));
  });
  m.def("add_refine_auto_blockify_v1_superblock", [](mlir::PassManager &pm,
                                                     int superBlockFactor) {
    if (superBlockFactor <= 0)
      throw py::value_error("super_block_factor must be greater than zero");
    TARefineAutoBlockifyV1SuperBlockOptions opts;
    opts.superBlockFactor = superBlockFactor;
    pm.addNestedPass<mlir::triton::FuncOp>(
        mlir::triton::createTARefineAutoBlockifyV1SuperBlockPass(opts));
  });

#if TRITON_ASCEND_HAS_INPROC_COSTMODEL
  m.def("resolve_costmodel_num_warps", mlir::ascend::resolveCostModelNumWarps,
        py::arg("module"), py::arg("num_warps"), py::arg("num_warps_explicit"));

  m.def(
      "add_select_simd_simt_costmodel",
      [](mlir::PassManager &pm, const std::string &mode,
         const std::string &profilePath, const std::string &actualTarget,
         int64_t numWarps, bool compileOn91095,
         bool wholeKernelSuperblockMaterializable,
         bool scopeSuperblockMaterializable,
         int64_t maximumWholeKernelSuperblockFactor,
         int64_t maximumScopeSuperblockFactor, int64_t logicalProgramCountHint,
         const std::string &analysisModulePath,
         const std::string &routeTransformCapabilityJSON,
         const std::string &reportFile) {
        mlir::ascend::SelectSimdSimtCostModelPassOptions opts;
        opts.mode = mode;
        opts.profilePath = profilePath;
        opts.actualTarget = actualTarget;
        opts.numWarps = numWarps;
        opts.compileOn91095 = compileOn91095;
        opts.wholeKernelSuperblockMaterializable =
            wholeKernelSuperblockMaterializable;
        opts.scopeSuperblockMaterializable = scopeSuperblockMaterializable;
        opts.maximumWholeKernelSuperblockFactor =
            maximumWholeKernelSuperblockFactor;
        opts.maximumScopeSuperblockFactor = maximumScopeSuperblockFactor;
        opts.logicalProgramCountHint = logicalProgramCountHint;
        opts.analysisModulePath = analysisModulePath;
        opts.routeTransformCapabilityJSON = routeTransformCapabilityJSON;
        opts.reportFile = reportFile;
        pm.addPass(mlir::ascend::createSelectSimdSimtCostModelPass(opts));
      },
      py::arg("pm"), py::arg("mode"), py::arg("profile_path"),
      py::arg("actual_target"), py::arg("num_warps"),
      py::arg("compile_on_910_95"),
      py::arg("whole_kernel_superblock_materializable") = false,
      py::arg("scope_superblock_materializable") = false,
      py::arg("maximum_whole_kernel_superblock_factor") = 64,
      py::arg("maximum_scope_superblock_factor") = 4,
      py::arg("logical_program_count_hint") = 0,
      py::arg("analysis_module_path") = "",
      py::arg("route_transform_capability_json") = "{}",
      py::arg("report_file") = "");

  m.def("add_materialize_simt_scopes", [](mlir::PassManager &pm) {
    pm.addPass(mlir::ascend::createMaterializeSimtScopesPass());
  });
#endif

  m.def("add_triton_to_structure",
        [](mlir::PassManager &pm, bool enableMaskFallbackConversion,
           bool optimizeDynamicOffset, bool compileOn91095,
           bool forceExplicitLoadTranspose) {
          pm.addPass(mlir::triton::createTritonToStructuredPass(
              enableMaskFallbackConversion, optimizeDynamicOffset,
              compileOn91095, forceExplicitLoadTranspose));
        });

  m.def("add_triton_control_flow_opt", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createTritonControlFlowOptPass());
  });

  m.def("add_triton_to_annotation", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createTritonToAnnotationPass());
  });

  m.def("add_mark_redundant_reduce_index", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createMarkRedundantReduceIndexPass());
  });

  m.def("add_triton_to_linalg",
        [](mlir::PassManager &pm, bool globalKernel, bool namedOps,
           bool enableNd2nzOnVector, bool enableSelectAnalysis,
           bool compileOn91095, const std::string &compileMode) {
          pm.addPass(mlir::triton::createTritonToLinalgPass(
              globalKernel, namedOps, enableNd2nzOnVector, enableSelectAnalysis,
              compileOn91095, compileMode));
        });

  m.def("add_tla_to_linalg", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createTLAToLinalgPass());
  });

  m.def("add_merge_concat_load_buffer", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::cfg::createMergeConcatLoadBufferPass());
  });

  m.def("add_triton_to_unstructure",
        [](mlir::PassManager &pm, bool compileOn91095,
           const std::string &compileMode, bool keepPureDiscreteGatherOnSimt) {
          TritonToUnstructureOptions opts;
          opts.compileOn91095 = compileOn91095;
          opts.compileMode = compileMode;
          opts.keepPureDiscreteGatherOnSimt = keepPureDiscreteGatherOnSimt;
          pm.addPass(mlir::triton::createTritonToUnstructurePass(opts));
        });

  m.def("add_triton_to_hfusion",
        [](mlir::PassManager &pm, bool compileOn91095) {
          pm.addPass(mlir::triton::createTritonToHFusionPass(compileOn91095));
        });

  m.def("add_discrete_mask_access_conversion",
        [](mlir::PassManager &pm, bool compileOn91095,
           const std::string &compileMode) {
          DiscreteMaskAccessConversionOptions opts;
          opts.compileOn91095 = compileOn91095;
          opts.compileMode = compileMode;
          pm.addPass(
              mlir::triton::createDiscreteMaskAccessConversionPass(opts));
        });

  m.def("add_triton_to_hivm", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createTritonToHIVMPass());
  });

  m.def("add_triton_to_llvm", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createTritonToLLVMPass());
  });

  m.def("add_normalize_debug_line_locations", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::createNormalizeDebugLineLocationsPass());
  });

  m.def("add_bubble_up_operation",
        [](mlir::PassManager &pm, bool compileOn91095) {
          BubbleUpOperationOptions opts;
          opts.compileOn91095 = compileOn91095;
          pm.addPass(mlir::triton::createBubbleUpOperationPass(opts));
        });

  m.def("add_dynamic_cv_pipeline",
        [](mlir::PassManager &pm, bool compileOn91095) {
          AddDynamicCVPipelineOptions opts;
          opts.compileOn91095 = compileOn91095;
          pm.addPass(mlir::triton::createAddDynamicCVPipelinePass(opts));
        });

  m.def(
      "add_graph_optimize",
      [](mlir::PassManager &pm, std::uint64_t ruleMask,
         std::uint64_t maxRewritesPerFunction, std::uint64_t ubCapacityBytes,
         std::uint64_t mappingUBCapacityBytes,
         std::uint64_t storeCoalescingUBBudgetBytes,
         const std::string &compileMode, std::uint64_t ubSafetyPercent,
         std::uint64_t reservedUBBytes, std::uint64_t mappingL0ACapacityBytes,
         std::uint64_t mappingL0BCapacityBytes,
         std::uint64_t mappingL0CCapacityBytes, std::uint64_t l0SafetyPercent,
         std::uint64_t coreNum, bool compileOn91095) {
        if (ruleMask > std::numeric_limits<std::uint32_t>::max())
          throw py::value_error("rule_mask must fit in uint32_t");
        const auto graphRuleMask =
            static_cast<mlir::triton::cfg::GraphOptimizationRuleMask>(ruleMask);
        if (!mlir::triton::cfg::isValidGraphOptimizationRuleMask(
                graphRuleMask)) {
          throw py::value_error("rule_mask contains unknown graph rule bits");
        }
        if (maxRewritesPerFunction > std::numeric_limits<unsigned>::max())
          throw py::value_error(
              "max_rewrites_per_function must fit in unsigned");
        if (ubCapacityBytes > std::numeric_limits<unsigned>::max())
          throw py::value_error("ub_capacity_bytes must fit in unsigned");
        if (mappingUBCapacityBytes > std::numeric_limits<unsigned>::max())
          throw py::value_error(
              "mapping_ub_capacity_bytes must fit in unsigned");
        if (storeCoalescingUBBudgetBytes > std::numeric_limits<unsigned>::max())
          throw py::value_error(
              "store_coalescing_ub_budget_bytes must fit in unsigned");
        if (ubSafetyPercent == 0 || ubSafetyPercent > 100 ||
            ubSafetyPercent > std::numeric_limits<unsigned>::max())
          throw py::value_error(
              "ub_safety_percent must be an unsigned value in [1, 100]");
        const std::uint64_t effectiveMappingUBCapacity =
            mappingUBCapacityBytes ? mappingUBCapacityBytes : ubCapacityBytes;
        if (reservedUBBytes > std::numeric_limits<unsigned>::max() ||
            reservedUBBytes > effectiveMappingUBCapacity)
          throw py::value_error("reserved_ub_bytes must fit in unsigned and "
                                "not exceed mapping UB");
        if (mappingL0ACapacityBytes > std::numeric_limits<unsigned>::max() ||
            mappingL0BCapacityBytes > std::numeric_limits<unsigned>::max() ||
            mappingL0CCapacityBytes > std::numeric_limits<unsigned>::max())
          throw py::value_error("mapping L0 capacities must fit in unsigned");
        if (l0SafetyPercent == 0 || l0SafetyPercent > 100 ||
            l0SafetyPercent > std::numeric_limits<unsigned>::max())
          throw py::value_error(
              "l0_safety_percent must be an unsigned value in [1, 100]");
        if (coreNum > std::numeric_limits<unsigned>::max())
          throw py::value_error("core_num must fit in unsigned");

        mlir::triton::cfg::GraphOptimizationOptions options;
        options.enabledRuleMask = graphRuleMask;
        options.maxRewritesPerFunction =
            static_cast<unsigned>(maxRewritesPerFunction);
        options.ubCapacityBytes = static_cast<unsigned>(ubCapacityBytes);
        options.mappingUBCapacityBytes =
            static_cast<unsigned>(mappingUBCapacityBytes);
        options.storeCoalescingUBBudgetBytes =
            static_cast<unsigned>(storeCoalescingUBBudgetBytes);
        options.ubSafetyPercent = static_cast<unsigned>(ubSafetyPercent);
        options.reservedUBBytes = static_cast<unsigned>(reservedUBBytes);
        options.mappingL0ACapacityBytes =
            static_cast<unsigned>(mappingL0ACapacityBytes);
        options.mappingL0BCapacityBytes =
            static_cast<unsigned>(mappingL0BCapacityBytes);
        options.mappingL0CCapacityBytes =
            static_cast<unsigned>(mappingL0CCapacityBytes);
        options.l0SafetyPercent = static_cast<unsigned>(l0SafetyPercent);
        options.coreNum = static_cast<unsigned>(coreNum);
        options.compileMode = compileMode;
        options.compileOn91095 = compileOn91095;
        pm.addPass(mlir::triton::cfg::createGraphOptimizePass(options));
      },
      py::arg("pm"),
      py::arg("rule_mask") = static_cast<std::uint64_t>(
          mlir::triton::cfg::kDefaultGraphOptimizationRuleMask),
      py::arg("max_rewrites_per_function") = 64,
      py::arg("ub_capacity_bytes") = 0,
      py::arg("mapping_ub_capacity_bytes") = 0,
      py::arg("store_coalescing_ub_budget_bytes") = 0,
      py::arg("compile_mode") = "simd_simt_template",
      py::arg("ub_safety_percent") = 80, py::arg("reserved_ub_bytes") = 0,
      py::arg("mapping_l0a_capacity_bytes") = 0,
      py::arg("mapping_l0b_capacity_bytes") = 0,
      py::arg("mapping_l0c_capacity_bytes") = 0,
      py::arg("l0_safety_percent") = 80, py::arg("core_num") = 0,
      py::arg("compile_on_910_95") = false);

  m.def("set_buffer_count", [](mlir::ModuleOp &module, const std::string &type,
                               int count) {
    mlir::triton::BufferCountManager mgr(module);
    if (type == "INTRA") {
      mgr.setBufferCount(mlir::triton::BufferCountManager::DepType::IntraCore,
                         count);
    } else if (type == "INTER") {
      mgr.setBufferCount(mlir::triton::BufferCountManager::DepType::InterCore,
                         count);
    } else if (type == "LOAD") {
      mgr.setBufferCount(mlir::triton::BufferCountManager::DepType::LoadStore,
                         count);
    }
  });

  m.def("set_enable_outer_main_loop", [](mlir::ModuleOp &module) {
    module->setAttr(CVPipeline::kEnableOuterMainLoop,
                    UnitAttr::get(module.getContext()));
  });
  m.def("set_enable_ub_refine_opt",
        [](mlir::ModuleOp &moduleop, bool enable) { return; });
  m.def("set_enable_buffer_insert_optimization", [](mlir::ModuleOp &moduleop) {
    OpBuilder builder(moduleop.getContext());
    moduleop->setAttr(CVPipeline::kInsertionOptimization,
                      builder.getUnitAttr());
  });
}

#if TRITON_ASCEND_HAS_INPROC_COSTMODEL
namespace {
struct AscendCostModelRuntimeOptions {
  bool allowUnregisteredDialect = false;
  bool enableCostModelPipeline = false;
  std::string argBindings;
  std::string hardwareConfig;
};

static void
parseAscendCostModelOptionString(const std::string &option,
                                 AscendCostModelRuntimeOptions &opts) {
  // Parse known keys while allowing commas inside values, e.g.
  // arg-bindings=arg8=256,arg9=80,arg10=32,pid_x=0
  auto startsWith = [](const std::string &s, const std::string &p) {
    return s.rfind(p, 0) == 0;
  };

  auto trim = [](std::string v) {
    while (!v.empty() && (v.back() == ' ' || v.back() == ',')) {
      v.pop_back();
    }
    size_t i = 0;
    while (i < v.size() && v[i] == ' ') {
      ++i;
    }
    return v.substr(i);
  };

  auto extractValue = [&](const std::string &key) -> std::string {
    const std::string needle = key + "=";
    size_t keyPos = option.find(needle);
    if (keyPos == std::string::npos) {
      return "";
    }

    size_t valueStart = keyPos + needle.size();
    size_t valueEnd = option.size();

    const std::string keys[] = {"arg-bindings", "hardware-config"};
    for (const auto &otherKey : keys) {
      if (otherKey == key) {
        continue;
      }
      const std::string otherNeedle = otherKey + "=";
      const std::string commaBoundary = "," + otherNeedle;
      const std::string spaceBoundary = " " + otherNeedle;

      size_t p1 = option.find(commaBoundary, valueStart);
      if (p1 != std::string::npos) {
        valueEnd = std::min(valueEnd, p1);
      }
      size_t p2 = option.find(spaceBoundary, valueStart);
      if (p2 != std::string::npos) {
        valueEnd = std::min(valueEnd, p2);
      }
    }

    return trim(option.substr(valueStart, valueEnd - valueStart));
  };

  // Fast path for single-key payloads passed as next argv token.
  if (startsWith(option, "arg-bindings=")) {
    opts.argBindings = trim(option.substr(std::string("arg-bindings=").size()));
    return;
  }
  if (startsWith(option, "hardware-config=")) {
    opts.hardwareConfig =
        trim(option.substr(std::string("hardware-config=").size()));
    return;
  }

  auto argBindings = extractValue("arg-bindings");
  if (!argBindings.empty()) {
    opts.argBindings = argBindings;
  }
  auto hardwareConfig = extractValue("hardware-config");
  if (!hardwareConfig.empty()) {
    opts.hardwareConfig = hardwareConfig;
  }
}

static AscendCostModelRuntimeOptions
parseAscendCostmodelArgs(const std::vector<std::string> &extraArgs) {
  AscendCostModelRuntimeOptions opts;
  for (size_t i = 0; i < extraArgs.size(); ++i) {
    const auto &arg = extraArgs[i];
    if (arg.empty()) {
      continue;
    }
    if (arg == "-allow-unregistered-dialect") {
      opts.allowUnregisteredDialect = true;
      continue;
    }
    if (arg == "-ascend-perf-model" || arg == "--ascend-perf-model") {
      opts.enableCostModelPipeline = true;
      if (i + 1 < extraArgs.size() && !extraArgs[i + 1].empty() &&
          extraArgs[i + 1][0] != '-') {
        parseAscendCostModelOptionString(extraArgs[++i], opts);
      }
      continue;
    }
    constexpr const char *kShortPrefix = "-ascend-perf-model=";
    constexpr const char *kLongPrefix = "--ascend-perf-model=";
    if (arg.rfind(kShortPrefix, 0) == 0) {
      opts.enableCostModelPipeline = true;
      parseAscendCostModelOptionString(arg.substr(std::strlen(kShortPrefix)),
                                       opts);
      continue;
    }
    if (arg.rfind(kLongPrefix, 0) == 0) {
      opts.enableCostModelPipeline = true;
      parseAscendCostModelOptionString(arg.substr(std::strlen(kLongPrefix)),
                                       opts);
      continue;
    }
  }
  return opts;
}

static double extractEstimatedTimeUs(mlir::ModuleOp module) {
  constexpr double CYCLES_PER_US = 1850.0;

  auto getCycleAttr = [&](llvm::StringRef name) -> std::optional<int64_t> {
    if (auto attr = module->getAttrOfType<mlir::IntegerAttr>(name))
      return attr.getInt();
    return std::nullopt;
  };

  // PipelineAnalysisPass computes loop-multiplied roofline cycles.  Older
  // callers looked for ascend.scheduled_cycles, so keep that first for
  // compatibility, then fall back to the weighted roofline summary.
  if (auto cycles = getCycleAttr("ascend.scheduled_cycles"))
    return static_cast<double>(*cycles) / CYCLES_PER_US;
  if (auto cycles = getCycleAttr("ascend.roofline_cycles"))
    return static_cast<double>(*cycles) / CYCLES_PER_US;
  if (auto cycles = getCycleAttr("ascend.simple_sum_cycles"))
    return static_cast<double>(*cycles) / CYCLES_PER_US;

  int64_t fallbackCycles = 0;
  module.walk([&](mlir::Operation *op) {
    if (auto cyclesAttr =
            op->getAttrOfType<mlir::IntegerAttr>("estimated_cycles")) {
      int64_t multiplier = 1;
      if (auto multiplierAttr =
              op->getAttrOfType<mlir::IntegerAttr>("loop_multiplier"))
        multiplier = std::max<int64_t>(1, multiplierAttr.getInt());
      fallbackCycles += cyclesAttr.getInt() * multiplier;
    }
  });
  return static_cast<double>(fallbackCycles) / CYCLES_PER_US;
}
} // namespace

static std::string
runAscendCostModelInProcess(const std::string &mlirText,
                            const std::vector<std::string> &extraArgs) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::affine::AffineDialect>();
  registry.insert<mlir::arith::ArithDialect>();
  registry.insert<mlir::func::FuncDialect>();
  registry.insert<mlir::math::MathDialect>();
  registry.insert<mlir::memref::MemRefDialect>();
  registry.insert<mlir::scf::SCFDialect>();
  registry.insert<mlir::tensor::TensorDialect>();
  registry.insert<mlir::ascend::AscendModelDialect>();
  registry.insert<mlir::triton::TritonDialect>();

  auto opts = parseAscendCostmodelArgs(extraArgs);
  if (!opts.enableCostModelPipeline) {
    throw std::runtime_error(
        "in-process costmodel requires '-ascend-perf-model'");
  }

  mlir::MLIRContext context(registry);
  if (opts.allowUnregisteredDialect) {
    context.allowUnregisteredDialects(true);
  }

  auto module = mlir::parseSourceString<mlir::ModuleOp>(mlirText, &context);
  if (!module) {
    throw std::runtime_error(
        "in-process costmodel failed to parse input MLIR module");
  }

  mlir::PassManager pm(&context);
  // Inline tt.call helpers (e.g. softmax's @max/@sum reduce helpers) into the
  // calling kernel BEFORE conversion/estimation. Without this, ops in a helper
  // invoked from inside a loop are estimated at the helper's top level (outside
  // the loop) and get loopMultiplier=1 instead of the caller's trip count, so
  // per-iteration ops like reductions are under-counted. TritonDialect
  // registers TritonInlinerInterface, so the generic MLIR inliner handles
  // tt.call (CallOpInterface). SymbolDCE then erases the now-dead private
  // helpers so their ops are not double-counted alongside the inlined copies.
  pm.addPass(mlir::createInlinerPass());
  pm.addPass(mlir::createSymbolDCEPass());
  pm.addPass(mlir::ascend::createConvertTritonToAscendPass());
  pm.addPass(mlir::ascend::createInsertDataTransfersPass());
  pm.addPass(mlir::ascend::createAssignOpIDsPass());
  {
    mlir::ascend::EstimateCyclesPassOptions estimateOpts;
    estimateOpts.argBindingsStr = opts.argBindings;
    estimateOpts.hardwareConfigPath = opts.hardwareConfig;
    pm.addPass(mlir::ascend::createEstimateCyclesPass(estimateOpts));
  }
  {
    mlir::ascend::PipelineAnalysisPassOptions pipelineOpts;
    pipelineOpts.argBindingsStr = opts.argBindings;
    pipelineOpts.hardwareConfigPath = opts.hardwareConfig;
    pm.addPass(mlir::ascend::createPipelineAnalysisPass(pipelineOpts));
  }

  if (mlir::failed(pm.run(*module))) {
    throw std::runtime_error("in-process costmodel pass pipeline failed");
  }

  const double timeUs = extractEstimatedTimeUs(*module);
  std::ostringstream os;
  os.setf(std::ios::fixed);
  os.precision(3);
  os << "Estimated Time: " << timeUs << " us\n";
  return os.str();
}

#endif

// Forward declaration for ascend_ir bindings (defined in ascend_ir.cc)
void init_ascend_ir(py::module &&m);
void init_buffer_ir(py::module &&m);
// TLA-specific builder bindings (defined in language/tla/cpp/tla_builder.cc)
void init_tla_builder(py::module &&m);

void init_triton_ascend(py::module &&m) {
  py::module_ libtriton = py::module_::import("triton._C.libtriton");
  init_buffer_ir(libtriton.def_submodule("buffer_ir"));

  auto passes = m.def_submodule("passes");
  // Host-only frontend scoring and bounded axis/factor planning.
  m.def("block_data_only_arguments",
        &mlir::triton::ascend::blockDataOnlyArguments,
        py::call_guard<py::gil_scoped_release>());
  m.def(
      "score_block_ttir",
      [](mlir::ModuleOp module, const std::string &request) {
        return mlir::triton::ascend::scoreBlockTtir(module, request);
      },
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "select_block_candidates",
      [](const std::string &request) {
        return mlir::triton::ascend::selectBlockCandidates(request);
      },
      py::call_guard<py::gil_scoped_release>());
  // load dialects

  m.def("serialize_block_input", [](mlir::ModuleOp module) {
    std::string data;
    llvm::raw_string_ostream stream(data);
    if (failed(mlir::writeBytecodeToFile(module, stream)))
      throw std::runtime_error(
          "cannot serialize block batching frontend input");
    return py::bytes(data);
  });

  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    registry.insert<mlir::triton::ascend::TritonAscendDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  init_triton_ascend_passes_ttir(passes.def_submodule("ttir"));

#if TRITON_ASCEND_HAS_INPROC_COSTMODEL
  m.def(
      "run_costmodel_inproc",
      [](const std::string &mlirText,
         const std::vector<std::string> &extraArgs) {
        py::gil_scoped_release release;
        return runAscendCostModelInProcess(mlirText, extraArgs);
      },
      py::arg("mlir_text"), py::arg("extra_args") = std::vector<std::string>{});
#else
  m.def(
      "run_costmodel_inproc",
      [](const std::string &, const std::vector<std::string> &) {
        throw std::runtime_error(
            "in-process costmodel bridge is not enabled in this build");
        return std::string();
      },
      py::arg("mlir_text"), py::arg("extra_args") = std::vector<std::string>{});
#endif

  // Initialize ascend IR bindings (ascendnpu_ir_builder, scope/hivm dialects)
  init_ascend_ir(m.def_submodule("ir"));
  // TLA builder bindings share the same "ir" submodule (def_submodule caches).
  init_tla_builder(m.def_submodule("ir"));
}
