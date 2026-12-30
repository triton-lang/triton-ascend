# Triton Ascend FAQ

## 1. 安装与环境配置

**Q: 如何正确安装Triton Ascend？是否支持pip直接安装？**

A: Triton Ascend各版本均支持pip直接安装：

```bash
pip install triton-ascend
```

**Q: 社区Triton和Triton Ascend能否同时存在？**

A: `triton-ascend 3.2.0`及以下不可以。需要先卸载社区Triton，再安装Triton Ascend。
`triton-ascend 3.2.1`及以上，Triton Ascend通过将Triton声明为安装依赖来缓解安装覆盖问题。
安装Triton Ascend时会先安装社区Triton，再由Triton Ascend覆盖同名目录，从而避免后续安装其他依赖Triton的软件包时再次安装Triton而覆盖Triton Ascend。
Triton Ascend 3.2版本在x86与ARM使用不同版本的社区Triton安装包的原因是社区从3.5版本开始才提供ARM版本安装包：x86依赖`triton==3.2.0`，ARM依赖`triton==3.5.0`。
3.6版本后依赖社区同版本Triton。

- 注：若安装Triton Ascend后，再安装依赖Triton的第三方软件包或者上游社区Triton本身，将覆盖掉已安装的Triton Ascend目录。此时需要先卸载社区Triton和Triton Ascend，再安装Triton Ascend。

```bash
pip uninstall triton
pip uninstall triton-ascend
pip install triton-ascend
```

<a id="faq-identify-chip"></a>
<a id="identify-chip-model"></a>

**Q: 如何确认芯片型号，避免选错镜像？**

A: 镜像标签中的芯片段（`910b`/`a3`/`950`）需要和真实芯片一致，选错镜像会导致镜像在机器上无法正常使用。

`npu-smi info`查询的信息较为简略（A3环境上可能只显示`Ascend910`）。请先执行`npu-smi info -m`获取NPU ID和Chip ID。Atlas A2/A3系列使用`-c`参数指定Chip ID，Ascend 950PR&950DT系列没有`-c`参数：

```bash
npu-smi info -m
# Atlas A2/A3: use the NPU ID and Chip ID; -i 0 -c 0 is used as an example
npu-smi info -t board -i 0 -c 0
# Ascend 950PR&950DT: no -c parameter; specify the NPU ID only
npu-smi info -t board -i 0
cat /etc/os-release
```

- 输出含`Chip Type`字段、没有`NPU Name`字段 → Atlas A2系列（Ascend910B）。SoC名为`Chip Type` + `Chip Name`（例如`Ascend` + `910B4` = `Ascend910B4`），镜像标签用`910b`；
- 输出含`NPU Name`字段、没有`Chip Type`字段 → Atlas A3系列（Ascend910_93）。SoC名为`Chip Name` + `_` + `NPU Name`（例如`Ascend910` + `_` + `9382` = `Ascend910_9382`），镜像标签用`a3`；
- 输出或设备名含`950` / `910_95` → Ascend 950PR&950DT系列，镜像标签用`950`。

例如Atlas A2产品的板卡信息中，存在`Chip Type`字段且`Chip Name`为`910B4`，对应SoC名`Ascend910B4`：

```text
    NPU ID                         : 0
    Chip ID                        : 0
    Chip Type                      : Ascend
    Chip Name                      : 910B4
    Chip Version                   : V1
```

已安装torch_npu时，可用设备名交叉确认（输出完整SoC名）：

```bash
python3 -c "import torch, torch_npu; print(torch.npu.get_device_name(0))"
```

| 芯片系列 | 典型标识 | 镜像标签 |
| --- | --- | --- |
| Atlas A2 | `Ascend910B1`/`910B2`/`910B3`/`910B4`等 | `910b` |
| Atlas A3 | `Ascend910_9362`/`9363`/`9372`/`9381`/`9382`/`9391`/`9392`等 | `a3` |
| Ascend 950PR&950DT | `Ascend950PR_*` / `Ascend910_95*` | `950` |

> 镜像标签中的`910b`、`a3`、`950`对应芯片，`debian12`、`ubuntu24.04`、`openeuler24.03`对应操作系统，请勿混用。若无法确认芯片型号，请先按上面的方法确认后再拉取镜像。

**Q: 能否在非Ascend硬件（如CUDA、AMD）上使用Triton Ascend？**

A: 不可以，只能在Ascend NPU硬件环境使用Triton Ascend。

<a id="faq-devlib-order"></a>

**Q: `import torch_npu`报`libruntime_common.so: undefined symbol ... ATCReportErrMessage`，如何解决？**

A: 通常是`LD_LIBRARY_PATH`中`devlib`库目录排在了完整库目录`lib64`之前，加载了缺符号的`liberror_manager.so`等库。`devlib`正常应位于`lib64`之后；source`set_env.sh`后建议检查顺序。

```bash
# Check the library directory order
echo "$LD_LIBRARY_PATH" | tr ':' '\n' | nl | grep -E 'devlib|lib64'
# Prepend the full library directory (replace with the actual install path)
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH"
```

验证：

```bash
python3 -c "import torch_npu; print('ok')"
```

## 2. 精度与数值一致性问题

**Q: NPU运行结果和PyTorch/CPU/GPU参考结果不一致，如何排查？**

A: 用例请参考[精度比对示例](./examples/07_accuracy_comparison_example.md)；调试方法请参考[解释器模式调试方法](./debug_guide/debugging.md#debug-interpreter-mode)。

## 3. 错误代码与异常处理

**Q: 为什么Kernel编译时报MLIRCompilationError？如何定位具体失败的Pass？**

A: 请参考[编译错误调试方法](./debug_guide/debugging.md#debug-compilation-error)。

**Q: 编译时出现`[Errno 39] Directory not empty`，如何排查？**

A: 如果`ConvertLinalgIRToBinary`的异常栈指向`tempfile.TemporaryDirectory`退出时的清理操作，请检查报错路径所在的文件系统。若临时目录位于NFS上，仍被打开的文件可能导致目录无法立即删除。编译临时目录由Python的`tempfile`选择，单独修改`TRITON_CACHE_DIR`不会改变该目录。

确认`/tmp`位于本地磁盘且空间充足后，在启动Python前设置独立的临时目录。将`your_script.py`替换为原来的入口脚本。打印的路径应与`$scratch`相同。

```bash
(
    scratch=$(mktemp -d /tmp/triton-ascend.XXXXXXXX) || exit 1
    trap 'rmdir "$scratch"' EXIT
    export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
    python3 -c 'import tempfile; print(tempfile.gettempdir())'
    python3 your_script.py
)
```

<a id="faq-aclnn-kernel-not-found"></a>

**Q: 运行算子时报错“aclnnAdd_5_AddAiCore cannot be found”（或类似aclnnXxx_*_*AiCore cannot be found），如何排查？**

A: 该错误表示CANN找不到当前芯片对应的算子内核配置，最常见原因是镜像或CANN与真实芯片不匹配（例如A3机器用了`910b`镜像）。请先按[确认芯片型号与镜像标签](#faq-identify-chip)确认芯片并改用匹配的镜像标签；宿主机安装场景请重装与芯片匹配的CANN kernel包，并确认`opp/built-in/data/op/<SoC>/`下存在对应内核配置。若芯片无误，检查是否残留`ASCEND_CUSTOM_OPP_PATH`等自定义算子路径，并在干净shell中重试。

## 4. 调试与日志

**Q: 如何开启详细日志输出？TRITON_DEBUG=1输出在哪？**

A: 可以使用TRITON_DEBUG=1获取详细的调试转储文件，请参考[调试转储文件（Dump Files）](./debug_guide/debugging.md#debug-dump-files)。

**Q: 能否在Kernel中打印中间张量值？tl.device_print是否可用？**

A: 可以使用tl.device_print打印Kernel中的张量，请参考[打印调试方法](./debug_guide/debugging.md#debug-printing)。

## 5. 开发与贡献

**Q: 如何本地构建并测试Triton Ascend？**

A: 本地构建和测试方法，请参考[通过源码安装Triton Ascend](./installation_guide.md#install-from-source)。

**Q: 提交PR需要通过哪些CI检查？**

A: PR的CI检查包括：编码安全与规范检查、开源片段检查、恶意代码检查、编译构建、开发者测试。

## 6. 性能调优

**Q: 有没有性能分析工具（profiler）可以使用？**

A: 有集成性能分析工具（profiler），请参考[算子性能调优方法](./debug_guide/profiling.md)。

## 7. UB Overflow常见问题

**Q: 编译时报“UB Overflow”错误，如何解决？**

A: UB Overflow是Triton Ascend开发中常见的问题，请参考[UB Overflow问题排查指南](./debug_guide/ub_overflow.md)排查问题。如果不知道如何减小每次计算的数据块，降低UB占用，可以使用Autotune来自动选择最优配置，Autotune的使用请参考[Triton Ascend autotune使用指南](./autotune_guide.md)。
此外，Ascend 950PR&950DT系列产品上可运行的算子迁移到Atlas A2系列产品、Atlas A3系列产品时，由于UB大小的差异可能导致UB Overflow。如果手动排查不出问题，也可采用Autotune自动选择最优配置。

## 8. Triton使用限制

**Q: Triton Kernel中指针参数有哪些使用限制？**

A: Triton Ascend编译器假设所有外部输入的指针参数本质上指向不同的内存区域，无法识别指针别名（Pointer Alias）场景。当多个指针参数在运行时实际指向同一块内存，但编译器无法获知这一事实时，可能导致优化失效或运行结果异常。例如：

```python
@triton.jit
def func(ptr0, ptr1):
    # load from ptr0 and do something
    # store to ptr0
    # load from ptr1 and do something
    # store to ptr1

in_out_tensor = torch.randn(shape)
func[grid](in_out_tensor, in_out_tensor)
```

上述代码中`ptr0`和`ptr1`实际指向同一块内存（即同一个`in_out_tensor`），但编译器无法识别这种指针别名关系，因此这种同一个张量同时作为多个指针参数传入的写法是不受支持的，对应的Kernel将无法启用相关优化。
