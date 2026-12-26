<img src="assets/icon.svg" width="48" height="48" alt="Orson icon">

# Orson

Turn a product brief and optional visual references into an editable commercial. Plan the timeline, render any scene, compare changes and export a silent MP4. Orson runs as a single-user desktop web app.

## Run locally

Use a recent Node.js installation with npm, a signed-in Codex CLI and Blender 4.3.2. The tested setup is Windows x64 with the native Codex executable. From the repository root, run the following in PowerShell.

```powershell
npm ci
codex login status
.\scripts\setup-blender.ps1
npm run dev
```

If sign-in is missing, run `codex login`. Open [Orson](http://localhost:3000). The optional PowerShell installer checks for the portable Windows Blender copy first, otherwise it downloads and verifies the release into `production/cache`. To use an existing installation, skip the installer and set `BLENDER_BIN` in `.env.local` to the absolute executable path. Set `CODEX_BIN` there if the CLI is outside PATH. FFmpeg and FFprobe are npm dependencies. Keep package install scripts enabled.

For a production build, stop the development server, run `npm run build`, then `npm start`. Run one server on localhost per checkout. Opening the same project in two server processes can schedule the same job twice.

## Make a film

1. **Describe the film.** Include the product, shot order, timing, materials, setting, and exact text in quotes. The starting format is landscape and 15 seconds unless your prompt or the controls set it. You can also use portrait or square.
2. **Add references.** Drop in JPEG, PNG, WebP, MP4, MOV or WebM files. Let Orson infer their roles or choose Product, Style and Motion. Use the scissors to trim video guidance. Each file can be up to 64 MiB, video up to 10 minutes and individual pictures up to 36 megapixels.
3. **Create timeline.** Select any scene, edit its prompt and render. While the shared product is building, choose **Queue scene**. A storyboard image is a still. **Film** plays through the timeline and **Scene** plays only the selected clip. Use Space for playback and the arrows for frame steps outside controls.
4. **Revise.** Click a visible part on a rendered frame or choose its name. Describe a finish or use a hex color. Review which scenes are affected before applying a shared change. Drag the divider, then keep or discard the take. History restores earlier versions. For shape changes, open **Product** and choose a scene or the shared design.
5. **Edit timing.** Drag a clip or use Alt and the arrow keys on a focused clip. Split at the playhead, change duration or fit the specified runtime. Click the project title to propose changes from a new master prompt. Review them before applying.
6. **Export.** Resolve pending comparisons, select 720p or native 1080p, and choose whether to use kept takes or render new directions. Orson finishes missing clips and checks the frame count and both sides of each cut. Download the silent 24 fps H.264 MP4 from Export.

Try this from a blank project.

> Make a three-second portrait film for Orbit, a desk lamp with a brass stem, cobalt round base, tilted blue dome and opal globe. Spend one second on the brushed brass joint, then pull back for two seconds to reveal the whole lamp on pale stone. No typography.

## What runs where

- Codex receives the brief, relevant reference images, time-stamped samples of selected video ranges and composition previews. It uses the local CLI sign-in and the account's available usage. Reference audio stays out of the film. Source files remain under `.orson/refs`.
- The model proposes geometry and motion as data. A validated set of modeling operations, assemblies, transforms, material definitions and custom meshes controls trusted Blender scripts. Orson does not run model-written Python. Cycles renders locally using a compatible GPU or CPU fallback.
- Disk projects, versions, maps, work instructions and completed exports live in `.orson/projects/<id>`. Reopen a project from Recent after a restart to resume queued work. Finished clips can be reused. Delete moves the project into `.orson/trash` and leaves the references in place. Back up the entire `.orson` folder to preserve a workspace.
- The activity button opens the queue for cancel and retry. Check [local setup](http://localhost:3000/api/create?setup=1) for CLI sign-in, renderer, available acceleration, media tools and free space. Missing dependencies do not prevent replaying saved clips.

## Limits

There is no product-category list. Unseen details, typography, mechanisms, fabric, reflections and complex shapes can be approximate. Inspect the previews and review notes. The automatic pass checks sample frames and can adjust framing, text placement and occlusion. It cannot guarantee a clean image on every frame. Transparent or very small parts are easier to choose by name. GPU jobs run one at a time, and the first product build and final renders can take minutes.

The original [watch example](http://localhost:3000/emerald) and [scene editor](http://localhost:3000/studio) remain separate from the main workflow. See [Orson Create](docs/ORSON-CREATE.md) for the product brief and [the original editor spec](docs/SPEC.md) for the earlier workflow.

## Verification

The [release checks](docs/ORSON-CHECKS.md) cover three new products, selective revision, recovery and export.

```sh
npm run typecheck
npm test
npm run test:verify
npm run build
```
