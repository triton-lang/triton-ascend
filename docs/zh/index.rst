Triton Ascend
=============

.. raw:: html

   <p style="text-align:center">
   <script async defer src="https://buttons.github.io/buttons.js"></script>
   <a class="github-button" href="https://github.com/triton-lang/triton-ascend" data-show-count="true" data-size="large" aria-label="Star triton-lang/triton-ascend on GitHub">Star</a>
   <a class="github-button" href="https://github.com/triton-lang/triton-ascend/subscription" data-icon="octicon-eye" data-size="large" aria-label="Watch triton-lang/triton-ascend on GitHub">Watch</a>
   <a class="github-button" href="https://github.com/triton-lang/triton-ascend/fork" data-icon="octicon-repo-forked" data-size="large" aria-label="Fork triton-lang/triton-ascend on GitHub">Fork</a>
   </p>

   <p style="text-align:center; margin-top: 4px;">
   <a href="https://deepwiki.com/triton-lang/triton-ascend"><img src="https://img.shields.io/badge/DeepWiki-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==" alt="Ask DeepWiki"></a>
   </p>

**Triton Ascend** 是适配华为昇腾处理器的Triton优化版本，主要用于提供高效的核函数自动调优、算子编译及部署能力，支持Atlas A2/A3和Ascend 950PR&950DT系列产品，兼容Triton核心语法的同时，针对华为昇腾NPU特性进行了深度优化，包括自动解析核函数参数、优化内存访问逻辑、完善安全部署机制等。

.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: 从这里开始

   最新动态 <doc_updates>
   版本说明 <release_note>
   快速入门 <quick_start>
   安装指南 <installation_guide>

.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: 教程与样例

   Vector算子开发 <programming_guide/vector_operator>
   Cube算子开发 <programming_guide/cube_operator>
   融合算子开发 <programming_guide/cv_fusion_operator>
   Triton Ascend Autotune <autotune_guide>
   Triton Ascend AOT编译 <aot_guide>
   典型算子样例 <examples/index>

.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: 开发指南

   Triton Ascend算子开发 <programming_guide/index>
   TLA亲和编程指南 <programming_guide/tla>
   Triton Ascend算子迁移 <migration_guide/index>
   Triton Ascend算子调试与调优 <debug_guide/index>
   环境变量与编译选项 <environment_variable_and_compiler_options_reference>

.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: API参考

   triton <python-api/triton>
   triton.language <python-api/triton.language>
   tla <python-api/tla>
   triton.testing <python-api/triton.testing>
   triton.language.extra.cann.extension <python-api/triton.language.extra.cann.extension>
   triton.language.extra.cann.libdevice <python-api/triton.language.extra.cann.libdevice>
   triton.extension.buffer.language <python-api/triton.extension.buffer.language>


.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: 特性说明

   架构设计与核心特性 <architecture_design_and_core_features>

.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: 常见问题

   Triton Ascend FAQ <FAQ>

.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: 社区

   贡献指南 <community/CONTRIBUTING>
   贡献者公约 <community/CODE_OF_CONDUCT>
   治理机制 <community/GOVERNANCE>
   Roadmap指南 <community/roadmap_guide>
   技术例会 <community/community_technical_meeting>
   Maintainers <community/MAINTAINERS>
   Contributors <community/CONTRIBUTOR>
   Issue 工作流指南 <community/issue-workflow-guidelines>
   安全声明 <community/SECURITYNOTE>
