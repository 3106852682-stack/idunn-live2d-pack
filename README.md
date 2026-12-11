# LangCore Live2D Studio — Official 3-in-1 Package Template

Official GitHub Template Repository for hosting **Full Live2D Characters**, **Custom Accessories**, **Declarative Plugins**, and **Sandboxed Widget Plugins** for [LangCore Live2D Studio](https://github.com/Misakago/langcore-live2d-studio) — 100% client-side, zero backend uploads.

## Try it live

Open this link to auto-load this template repository (remote 47-layer Live2D character + GitHub Octocat headband + declarative Cyber Vibes plugin + Pomodoro Buddy sandbox plugin):

```text
https://langcore-live2d-studio.togetherconsider.workers.dev/?pkg=Misakago/langcore-live2d-package-template
```

## What's Inside

1. **`langcore.json` (Schema v1)**: Unified package manifest declaring characters, accessories, and plugins.
2. **Full Live2D Character (`characters/octocat-langcore/`)**: Complete `pack.json` + `rig.json` + 47 transparent PNG layers loaded remotely via jsDelivr / GitHub Raw.
3. **Custom Accessory (`assets/octocat-headband.png`)**: 512×320 transparent RGBA GitHub Octocat headband anchored to `head`.
4. **Tier 1 Declarative Plugin (`plugins/cyber-vibes/plugin.json`)**: Zero-code custom expressions, looping keyframe motion, and stage gradient themes.
5. **Tier 2 Sandboxed Plugin (`plugins/pomodoro-buddy/index.html`)**: Interactive Pomodoro widget running inside `<iframe sandbox="allow-scripts">` with strict CSP (`default-src 'none'`) and explicit user permission approval.

## How to Create Your Own Repository

1. Click **"Use this template"** on GitHub to create a **public** repository.
2. Edit `langcore.json` and replace/add your own character rig, transparent PNG accessories, or plugins.
3. Share your live link:
   `https://langcore-live2d-studio.togetherconsider.workers.dev/?pkg=<your-username>/<your-repo>`
   *(Tip: pin a release tag like `@v1.0.0` for immutable CDN caching!)*

## Disclaimer / 免责声明

Third-party GitHub repositories are hosted and maintained by their respective authors. LangCore Live2D Studio does not host, review, or assume responsibility for third-party characters, accessories, or plugins. Sandboxed script plugins are never executed automatically and require explicit user approval.
