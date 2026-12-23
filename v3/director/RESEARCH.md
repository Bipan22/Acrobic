# Research-to-implementation decisions
- https://github.com/heygen-com/hyperframes/blob/main/docs/packages/cli.mdx : candidate for HTML composition, snapshots, layout/contrast checks and rendering. Node 22.19+, FFmpeg. Evaluate pinned release, license and offline behavior before installation. No hosted features or account login.
- https://github.com/heygen-com/hyperframes/blob/main/skills/hyperframes-cli/SKILL.md : inspect actual frames before delivery, separate static lint and runtime checks. Adopt this process, not external telemetry.
- https://motion-canvas.io/docs/layouts/ and https://motion-canvas.io/docs/hierarchy/ : reusable nested layout and scene trees; avoid manually placing every text element.
- https://schoolofmotion.com/blog/guide-completing-motion-design-project : style frames and narration-timed animatic before production boards.
## Reference-derived patterns (generic, no private media)
Use subject action rather than camera-only motion. Establish scale, then cut to detail; maintain spatial continuity. Reveal information in stages; hold long enough to read. Use recurring visual motifs only when they advance the story. Keep foreground, subject and background distinct. Choose real footage for difficult human motion. Do not copy reference palettes, effects or captions blindly. No mandatory sound effects or music.
## Acceptance
A style frame is a near-final composition, not a diagram of the intended composition. Inspect at phone size and full resolution. Check text contrast, safe areas, focal point, asset fidelity, depth, lighting and editorial purpose. Then approve an animatic with narration timing. Only then render full resolution. The gate module checks metadata completeness, not visual merit. Approval is manual and must not be fabricated.
