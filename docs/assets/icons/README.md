# Torch Init Lens Icon Concepts

Three `Lens + Flame` icon concepts for `torch-init-lens`, optimized for README/package usage.

## Shared SVG Contract

- Canvas: `viewBox="0 0 128 128"`
- Asset type: pure SVG (no fonts, no external links, no embedded raster)
- Primitive budget: `<= 6` visible primitives in base composition
- Stroke sizing: even-numbered stroke widths for crisp downscaling
- Clear space target: keep at least `12px` interior margin from icon edge

## Shared Tokens

| Token | Value | Use |
| --- | --- | --- |
| `--slate-900` | `#1F2937` | Lens ring/handle (A color) |
| `--slate-700` | `#334155` | Aperture blade depth |
| `--steel-500` | `#64748B` | Aperture neutral blades |
| `--steel-300` | `#94A3B8` | Aperture highlight blade |
| `--amber-500` | `#F59E0B` | Flame/accent warm tone |
| `--orange-500` | `#F97316` | Flame body alt |
| `--orange-600` | `#EA580C` | Flame core |
| `--navy-900` | `#0F172A` | Badge background (C color) |
| `--cyan-400` | `#22D3EE` | Signal arc |
| `--mono-900` | `#111827` | Primary monochrome dark |
| `--mono-000` | `#FFFFFF` | Monochrome light detail |
| `--stroke-lg` | `10` | Handles |
| `--stroke-md` | `8` | Rings |
| `--stroke-sm` | `6` | Secondary curves |
| `--radius-badge` | `22` | Rounded square badge corners |

## Concepts

| Concept | Color | Monochrome | Strengths | Tradeoffs | Best Use |
| --- | --- | --- | --- | --- | --- |
| A - Lens Core Flame | ![Concept A color](./til-icon-concept-a-color.svg) | ![Concept A mono](./til-icon-concept-a-mono.svg) | Most literal and recognizable `lens + torch` metaphor; reads well at small sizes | Slightly more familiar icon language (less abstract uniqueness) | Package icon, README hero, CLI docs |
| B - Aperture Flame | ![Concept B color](./til-icon-concept-b-color.svg) | ![Concept B mono](./til-icon-concept-b-mono.svg) | Strong "analysis/precision" signal; center knockout creates distinctive flame silhouette | Slightly denser geometry at tiny sizes | Advanced docs, analyzer-focused branding |
| C - Signal Lens | ![Concept C color](./til-icon-concept-c-color.svg) | ![Concept C mono](./til-icon-concept-c-mono.svg) | Conveys diagnostics and trends; badge form is app-friendly | Badge can feel heavier than open icons in inline contexts | Slides, cards, product surfaces |

## Recommendation

Primary recommendation for `torch-init-lens` branding: **Concept A** (`til-icon-concept-a-color.svg` and `til-icon-concept-a-mono.svg`).

Reasoning:
- Best semantic match to "inspect initialization behavior"
- Clear silhouette in README/package contexts
- Easiest to adapt to favicon and monochrome contexts

## Validation Checklist

- Confirm XML validity: `xmllint --noout docs/assets/icons/*.svg`
- Confirm contract: each file uses `viewBox="0 0 128 128"`
- Visual checks at `16, 24, 32, 64, 128` px on light and dark backgrounds
- Favicon sanity check from monochrome variants at `32x32`
