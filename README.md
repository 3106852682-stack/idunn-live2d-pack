# Idunn Live2D Character Pack (伊登角色包)

`langcore-live2d-studio` 外部角色扩展包，角色为绿发羽翼精灵 **伊登（Idunn）**。

## v2.0.0 更新说明
- **保留原生温柔眼型**：基于第一版原生 14 个睁眼素材图层进行 B 方案优化，统一面部与眼部清晰度和暖色线稿质感。
- **单层虹膜结构（48 部件）**：无拆分瞳孔层，避免眼神移动时出现双层错位。
- **严格分层与 11 组 `clipBy` 蒙版**：虹膜、主/副高光、星星眼均严格裁剪在眼白（`eye_R/L_sclera`）内，且眼白紧贴上睫毛下沿，360° 转动头部时不会穿帮。
- **温和自然眼神追踪**：收窄 `eyeGaze` 移动幅度，避免上视翻白眼与左右斜视。
- **表情细节修复**：独立左右腮红（`blush_R` / `blush_L`）、干净闭合眼与无嘴角杂点口型。

## 预览方式
推送至 GitHub 仓库后，使用最新 commit 的 7 位短 SHA 绕过 CDN 缓存：

```
https://langcore-live2d-studio.togetherconsider.workers.dev/?pkg=3106852682-stack/idunn-live2d-pack@<7-char-sha>
```
