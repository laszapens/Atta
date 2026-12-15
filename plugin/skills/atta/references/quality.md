# 交付前自检

- [ ] 已记录最终 `model_id` 和可重建的 Spec v3 `graph` 或 `assembly`。复用种子时还记录了哈希、预设和实际参数。
- [ ] `atta_inspect` 中的 `facts.bbox_mm.size` 符合关键尺寸。单件核对 `closed`、`genus`、`n_components` 和 `volume_mm3`。一块有一个贯通孔的平板通常为属数 1。
- [ ] 在 `constraints` 中声明关键尺寸及工艺下限。使用 `level="strict"` 核对 `min_wall_mm`。壁厚是射线采样近似，若检查被跳过，需要另行确认关键部位。
- [ ] 需要时调用 `atta_module` 的 `perception` 检查轮廓或用 `assembly` 检查运动。`atta_inspect(preview=true)` 可生成 `native_numpy` 诊断图。
- [ ] 禁止三角网格倒角。硬表面用 B-Rep `fillet`、`chamfer`，有机表面用 SDF 过渡。保留必要功能边，复查孔口和壁厚。
- [ ] 阅读 `verify.verdict` 和 `issues[]`。`fail` 阻止交付，`degraded` 需处理警告或取得明确许可后设 `allow_degraded=true`。答复中保留原始判决。
- [ ] `atta_deliver` 重新运行标准校验。另存严格验收回执，并核对 `status`、`files[]`、`sha256` 和 `manifest_path`。出现 `partial` 时逐项报告缺失的格式及原因。
- [ ] 最终答复提供模型 ID、尺寸、校验级别、判决、产物路径和遗留限制。
