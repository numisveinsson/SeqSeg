# SeqSeg brand kit

Logo, wordmark, icons and favicons for **SeqSeg — Sequential Vessel Segmentation**.
All artwork is vector (SVG) with text converted to outlines, so no fonts need to be installed to use it. PNGs are exported from the SVGs.

## What to use where

| Use | File |
|---|---|
| README header, docs site, slides, posters | `logo/seqseg-logo.svg` (on dark: `seqseg-logo-dark.svg`) |
| Nav bars, small headers (under ~300 px wide) | `logo/seqseg-logo-compact.svg` (on dark: `-dark`) |
| Where the icon is shown separately, or there's no room for it | `wordmark/seqseg-wordmark.svg` (on dark: `-dark`) |
| Title slides and posters, with no icon nearby | `wordmark/seqseg-wordmark-traced.svg`: the traced alternate wordmark |
| App icon, avatars, 64 px and up | `icon/seqseg-icon.svg` and `icon/seqseg-icon-{1024,512,256,128,64}.png` |
| 48 px and below | `icon/seqseg-icon-small.svg` and `icon/seqseg-icon-small-{48,32,16}.png` |
| 3D Slicer extension icon (128 × 128) | `icon/slicer-extension-icon-128.png` |
| Website favicon | `favicon/` folder (see the snippet below) |
| GitHub repo social preview (Settings → Social preview) | `social/github-social-preview.png` (1280 × 640) |
| Stickers, talks, a looping loader | `extras/` |
| Fun animations for talks, social posts and the README | `animations/` (see below) |
| Animated logo: the segmentation grows through the vessel tree (talk intros, README, social posts) | `extras/seqseg-logo-segmentation.gif` (on dark: `-dark`), icon only: `extras/seqseg-icon-segmentation.gif` |

**Two icons, one shape.** The main icon shows a red segmentation mask over a vessel tree on a grainy scan. Below 64 px the scan texture turns to mush, so small sizes use the flat white vessel tree on red. It's the same tree, so the two read as one mark.

**Don't use the traced wordmark next to the icon.** It already carries the idea, so pairing them doubles it up. Next to the icon, use the solid wordmark, which is what the lockups do.

## Animations

| File | What it shows |
|---|---|
| `animations/seqseg-in-action.gif` | A box steps along each vessel, segmenting as it goes: the main vessel first, then each branch. The closest to how SeqSeg works. |
| `animations/seqseg-snake.gif` | Pixel snakes eat their way up the tree, splitting at each branch point |
| `animations/seqseg-transit.gif` | Trains run the vessel tree as a metro map and light up the stations |
| `animations/seqseg-mascot.gif` | The red blood cell mascot rolls up a vessel, segmenting it as it goes |
| `animations/seqseg-neon.gif` | The neon wordmark switching on letter by letter |
| `animations/seqseg-slice-sweep.gif` | A scan line sweeps down and builds "Seg" slice by slice |

The logo animations (`seqseg-logo-segmentation*.gif`, `seqseg-icon-segmentation.gif`) are in `extras/`.

## Favicon snippet

```html
<link rel="icon" href="/favicon.ico" sizes="48x48">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
```

## Colours

| Name | Hex | Use |
|---|---|---|
| SeqSeg red | `#D63A2C` | "Seg", the mask, accents |
| Ink | `#262626` | "Seq", body text |
| Gray | `#5F5F5F` | Tagline |
| Night | `#1E1E1E` | Dark backgrounds |
| Red on dark | `#E5483A` | "Seg" on dark backgrounds |
| Text on dark | `#F4F4F4` | "Seq" on dark backgrounds |
| Tagline on dark | `#BDBDBD` | Tagline on dark backgrounds |

## Typography

- Wordmark: **DM Sans Bold Italic**
- Tagline: **DM Sans SemiBold Italic**
- DM Sans is free under the SIL Open Font License, from Google Fonts. It's only needed for new text such as slide titles. The logo files already have the letters outlined.

## Spacing and minimum sizes

- Keep clear space around the logo of at least a quarter of the icon's width.
- Full logo: at least 200 px (or 40 mm) wide. Below that, use the compact logo.
- Compact logo: at least 120 px wide.
- Main icon: 64 px and up. Small icon: 48 px and below.

## Please don't

- Recolour, stretch, skew or add effects to the logo.
- Swap the red and ink between "Seq" and "Seg".
- Put the light logo on a busy or mid-tone background. Use the dark version, or put it on a solid panel.
