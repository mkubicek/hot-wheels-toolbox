# LiDAR against photos

What gives the better 3D model of this toy: the LiDAR scanner of a phone, or ordinary photos? The toy is about 1 m long and made of thin plastic. We had both kinds of models, so we tested them against each other.

- **Shape: photos.** In eight photos that no model was made from, our photo meshes fit two to three times better than our scans of the whole toy, and about three times better than our LiDAR close-ups.
- **Size in millimetres: open.** Photos alone have no size. Our photo meshes got theirs from a scan.
- **Jump 3: neither.** Both kinds of finished models are too coarse there. We measured the gap and the drop in the photos themselves.
- **One big doubt:** the app may have made the two scans of the whole toy from photos, without LiDAR. See [section 5](#5-the-5-mm-grid).

![LiDAR close-up, photo mesh and clean model of the same part of the toy](results/side_by_side.png)

## Which tools, which settings, which error

This is about the middle of the toy, the only part that the LiDAR close-ups show. A and B are the two copies of the track. The names in quotation marks are those in the film [`scan_to_model.mp4`](../../figures/scan_to_model.mp4).

| Model | Tool and conditions | Typical error | Best and worst photo |
|---|---|---|---|
| **LiDAR close-up** ("Scaniverse LiDAR") | The app Scaniverse on an iPhone 16 Pro, which has a LiDAR scanner. One quick close-up scan of each track. All corners lie on a 5 mm grid. Not noted: version, mode and settings of the app, and how long a scan took | 6.4 mm | 5.4 to 8.2 mm |
| **photo mesh** ("Object Capture") | Apple's Object Capture (RealityKit) on a Mac, started with [`recon.swift`](../../code/capture/tools/recon.swift): detail `full`, feature sensitivity `high`, photos in any order, no automatic cut-out. 200 photos of A and 108 of B, 12 megapixels, taken with a second phone. The software placed 193 and 105 of them. Of the 108 of B, 85 went in with stronger compression. Not noted: version of macOS | 2.0 mm | 0.8 to 4.2 mm |
| **clean model** ("Refined, redrawn") | Drawn for A only, tested on both tracks. SIFT points matched between the same photos of A, then our own bundle adjustment with 25,669 points for exact cameras ([code/measure/photos](../../code/measure/photos/README.md)). Edges and corners read off the photos, many of them by eye, with photo mesh A as a guide. Then every part drawn again in Blender 5.0.1, by scripts ([code/model](../../code/model/README.md)) | 1.1 mm | 0.5 to 2.2 mm |

- **The test:** the outline of the toy in eight photos that no model had seen, four of each track. Every model got its own best camera, so it is about the shape, not about the size. The typical error is the middle error (median) of a photo, averaged over the eight photos. More: [the test inside the box](#only-the-part-that-the-lidar-close-ups-show).
- **The 1.1 mm belong to the finished clean model, to all its steps together.** The bundle adjustment alone gives exact cameras, no surface. What each step adds was not measured.
- **This is no ranking of LiDAR and photogrammetry.** We had one toy, one quick scan of each track and one set of settings. Other scanners, apps and settings may do better.

## The models

| Name | Made from | In this repository |
|---|---|---|
| photo mesh A, B | 193 and 105 photos of 12 megapixels, calculated with Apple's Object Capture | yes |
| whole-toy scan A, B | one short scan each with an iPhone 16 Pro and the app Scaniverse | no, the scans show the room |
| LiDAR close-up A, B | one short scan each of the middle of the toy, same phone and app | yes, table and room cut away |
| clean model | built from numbers measured in the photos of A, with photo mesh A as a guide | yes |

Photo meshes and scans were cut down to the toy by the same rule: outline seen from above, height above the table, colour. The meshes in `models/` hold no colours. So `background_triangles.json` lists the 1% of the triangles of the photo meshes that this rule left out.

## 1. Outline test

Eight photos had not been used for any model. In each one the outline of the toy was compared with the outline of the models. Every model got its own best camera position. So the test looks at the shape, not at the size.

![Errors in each of the eight photos](results/outline_test.png)

| All eight photos | From the real outline to the model, middle | closer than 2 mm | From the model to the real outline, middle | closer than 2 mm |
|---|---|---|---|---|
| photo meshes | 0.56 mm | 77% | 1.42 mm | 59% |
| whole-toy scans | 1.52 mm | 56% | 3.15 mm | 40% |
| clean model | 0.23 mm | 97% | 0.78 mm | 81% |

- The photo mesh was closer in all eight photos and in both directions. In single photos the scan is 1.3 to 3.6 times worse. Every photo: [outline_test.csv](results/outline_test.csv).
- On B a part of the difference is the orange loop. It is almost completely missing in the scan.
- One pixel covers 0.35 to 0.6 mm. So the 0.56 mm of the photo meshes are about as small as this test can show.
- The first two numbers of the clean model are too good by design: only outline points closer than 3 mm to this model were counted.

The photos are private. The script is here, but it cannot run without them.

### Only the part that the LiDAR close-ups show

The test above has no sure LiDAR in it, see [section 5](#5-the-5-mm-grid). So we repeated it with the LiDAR close-ups: the same eight photos, but only the outline inside the box of the close-up. A point of the outline counts if at least one of the three models has its own outline closer than 15 mm. So all three are judged by the same points. Whether a point lies in the box is read from the photo mesh or the clean model, whichever fits better there. 0.7 pixel, about 0.3 mm, is taken off every distance, because the outline of a model consists of whole pixels. Without that the averages below would be 6.7, 2.3 and 1.4 mm.

| Middle error of a photo | Average of the eight photos | Best photo | Worst photo |
|---|---|---|---|
| LiDAR close-up | 6.4 mm | 5.4 mm | 8.2 mm |
| photo mesh | 2.0 mm | 0.8 mm | 4.2 mm |
| clean model | 1.1 mm | 0.5 mm | 2.2 mm |

**The size of the numbers depends on which points count. The order does not.**

| Points that count | Share of the outline | LiDAR close-up | photo mesh | clean model |
|---|---|---|---|---|
| any model closer than 15 mm (table above) | 75% | 6.4 mm | 2.0 mm | 1.1 mm |
| photo mesh or clean model closer than 15 mm | 70% | 6.2 mm | 1.6 mm | 0.9 mm |
| photo mesh or clean model closer than 3 mm | 55% | 5.4 mm | 0.7 mm | 0.4 mm |

The mean error is much higher than the middle one, 10.0, 6.8 and 4.9 mm in the first line, because some points are very far off. Every photo: [outline_in_box.csv](results/outline_in_box.csv). The rules: [outline_in_box_rules.csv](results/outline_in_box_rules.csv).

## 2. Distance between the surfaces

Each scan is laid onto the photo mesh of the same track, without changing its size. Then the distance from one surface to the other is measured at 100,000 points, in both directions. For a close-up only the part of the photo mesh inside its box counts.

| Scan | From the scan to the photo mesh, middle | 90% are below | From the photo mesh to the scan, middle | 90% are below | Can you repeat it? |
|---|---|---|---|---|---|
| LiDAR close-up A | 3.9 mm | 12.5 mm | 6.3 mm | 26.6 mm | yes |
| LiDAR close-up B | 4.0 mm | 12.1 mm | 5.9 mm | 21.2 mm | yes |
| whole-toy scan A | 1.8 mm | 5.8 mm | 2.3 mm | 8.0 mm | no |
| whole-toy scan B | 2.5 mm | 7.8 mm | 3.4 mm | 16.5 mm | no |

The way back is longer, mostly because parts of the toy are missing in the scans. A distance does not say which of the two is wrong. Only the outline test does. All numbers: [distances.csv](results/distances.csv).

**Size.** Whole-toy scan A is 1.0% larger than photo mesh A, scan B 1.7% larger than photo mesh B (± 0.5). The photo meshes got their size from scan A, and still they differ: for the size, loose points of the photo model were laid onto the scan, here the finished surfaces are compared. Nothing we have settles which size is right. Lengths of single parts: [sizes.csv](results/sizes.csv).

**Which copy is it?** The scans cannot tell. Both close-ups fit photo mesh A a little better, although one of them shows track B.

## 3. Jump 3

One automatic rule read the gap and the drop from every model, in nine cuts side by side.

![Cuts through jump 3 of all models in this repository](results/jump_3_cuts.png)

| Middle of the readable cuts, lowest to highest in brackets | Gap on A | Drop on A | Gap on B | Drop on B |
|---|---|---|---|---|
| **measured in the photos**, two measurements | **60.0 and 60.2 mm** | **30.3 and 30.25 mm** | **60.9 and 60.65 mm** | **29.3 and 29.25 mm** |
| whole-toy scan | 59.5 (58.6 to 60.9) | 30.7 (29.3 to 35.1) | 140.3 (127.8 to 143.6) | 33.1 (31.7 to 35.4) |
| photo mesh | 62.5 (61.4 to 64.4) | 33.8 (32.0 to 39.6) | 98.1 (79.9 to 102.5) | 34.4 (30.3 to 52.2) |
| LiDAR close-up | 82.1 (78.8 to 83.6) | 31.9 (24.9 to 35.4) | 111.7 (103.1 to 120.0) | 36.8 (24.4 to 45.1) |
| clean model | 60.2 (59.2 to 61.1) | 29.9 (29.1 to 30.6) | | |

So the finished photo meshes are **not** better than the scans here. On A the whole-toy scan comes closer to the gap measured in the photos than the photo mesh does. On B all of them fail, because parts of the edges are missing.

## 4. How well does it repeat?

| What was compared | Middle distance | What it means |
|---|---|---|
| photo mesh B and photo mesh A | 1.2 mm | two copies of the toy, so real differences are in it. Errors that both meshes share do not show |
| whole-toy scan B and whole-toy scan A | 2.1 mm | the same comparison for the scans |
| LiDAR close-up and whole-toy scan of the same track | 4.6 mm on A, 4.6 mm on B | a coarse scan of the middle against a finer one of the whole toy. It does not show how well two equal scans agree |

Nobody made two equal scans of the same track. So the repeatability of the scanner itself was not measured.

## 5. The 5 mm grid

The corners of both close-ups sit on a grid of 5.0 mm, in all three directions. That is what a LiDAR scan looks like when the app collects the depth values in small cubes. A [paper](https://www.mdpi.com/2076-3417/16/4/2100) gives the same 5 mm for "Area", one of the LiDAR modes of the app. The photo meshes have no grid.

![Only the LiDAR close-ups follow a grid, at 5 mm](results/scan_grid.png)

**The two whole-toy scans have no grid either.** The app has a mode that works from photos ([release notes](https://www.nianticspatial.com/capture/scaniverse-release-notes)). So it may have made these two from photos. This is a conclusion from the files, not a proof: they do not name the mode, and nobody noted it.

If it is true, the first table of the outline test compares a quick photo model with a careful one and says nothing about LiDAR. The close-ups show only the middle of the toy, and their cut edges would have counted as errors there. That is why they got [their own test](#only-the-part-that-the-lidar-close-ups-show), inside their own box.

## Before you quote a number

- **Do not say that the photos gave better millimetres.** Their size came from whole-toy scan A, for both tracks. It could be confirmed only to about 2.5%.
- **The effort was very unequal:** 193 and 105 photos against one short scan each. So the 6.4 mm say how far off our quick scans were, not what the scanner can do.
- **These are finished files, not raw data** of the scanner. What the app did in between is not known.
- **One direction of the outline test may favour the photo meshes a little.** The real outline points in it were picked with the clean model, and that was drawn with photo mesh A as a guide. The other direction does not use the clean model. There the photo meshes are 2.2 times better.
- **The clean model is no neutral judge** for the same reason. We did not use it to decide which method is better.
- **The toys were touched** between the scans and the photos for the meshes: cells were changed and cars were launched. Parts may have moved a little. The eight test photos were taken soon after the scans of the whole toy, so this works against the photo meshes, not for them.

## Why is phone LiDAR so coarse?

**It measures few points.** The scanner sends a fixed pattern of laser dots. A study counted 576 dots on the iPhone 12 Pro [[1]](https://www.nature.com/articles/s41598-021-01763-9), a teardown 112 on the iPhone 15 Pro [[2]](https://imagesensors.org/Past%20Workshops/2024%20ISSW/Papers/R06.1.pdf). There is no official number for our iPhone 16 Pro. A teardown video saw nearly the same pattern as on the 15 Pro, but we know only a summary of it [[3]](https://skip.watch/en/IBjISNB3Y3g). So it is at most a few hundred dots for each shot. One of our photos has 12 million pixels.

**Software fills in the rest.** Apps that use Apple's ARKit get a depth picture of 256 x 192 points. Apple says that a machine learning model makes such pictures from the LiDAR data and the colour picture [[4]](https://developer.apple.com/videos/play/wwdc2022/110429/). On an iPhone 13 Pro, about 15 new depth pictures per second were measured [[5]](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10537187/).

**The app builds the surface from cubes.** In our close-ups they are 5 mm wide. The walls of the toy are only about 1.5 to 2 mm thick.

Our own estimate, not from a source: at 80 cm distance one pixel of a photo covers about a quarter of a millimetre, one point of the depth picture about 4 mm, and the laser dots of one shot land several centimetres apart.

What others measured:

| Object | LiDAR | Photos | Source |
|---|---|---|---|
| sculpture, 75 cm high; iPad Pro with Scaniverse, photos with a mirrorless camera | 3.5 mm (middle) | 1.5 mm | [Sensors 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9657006/). It names "much less frequent sampling" as the main reason |
| pipes, about 0.7 m high; iPhone 13 Pro for both | 27 mm too short on average | below 3 mm | [Sensors 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12473222/) |
| three objects of about 13 to 17 cm; iPhone 16 Pro Max for both | 2.4 to 2.7 mm (RMSE) | 1.5 to 1.7 mm | [2025 study, in Turkish](https://dergipark.org.tr/tr/download/article-file/5510063) |
| wooden boxes in a field of 1 m; iPad Pro | 15.3 mm (RMSE) | not tested; survey laser scanner 5.0 mm | [Geodetski vestnik 2024](https://geodetski-vestnik.com/arhiv/68/2/145_Vipavec_Kregar.pdf) |
| objects up to 40 cm high; six phones | first tries failed | below 1 mm | [ISPRS Archives 2024](https://isprs-archives.copernicus.org/articles/XLVIII-2-W8-2024/211/2024/isprs-archives-XLVIII-2-W8-2024-211-2024.pdf) |

What these sources do **not** show:

- We found no test of the iPhone 16 Pro itself, and none of a thin-walled toy of 1 m.
- The number of dots is not the whole story. A scan adds up many shots. So noise, drift and the smoothing of the app count too.
- Photos are not always better. Very thin or shiny objects are hard for them too, and the size has to come from somewhere else [[6]](https://developer.apple.com/documentation/realitykit/capturing-photographs-for-realitykit-object-capture). A careless set of photos may well lose against LiDAR.
- "Made with Scaniverse" does not mean "made with LiDAR". One paper says that its Detail mode works from photos alone [[7]](https://isprs-archives.copernicus.org/articles/XLVIII-2-W8-2024/431/2024/isprs-archives-XLVIII-2-W8-2024-431-2024.pdf). Papers disagree about the grid of its LiDAR modes "Area" and "Speed": 5 and 10 mm in [one](https://www.mdpi.com/2076-3417/16/4/2100), 40 and 120 mm in [the other](https://isprs-archives.copernicus.org/articles/XLVIII-2-W8-2024/431/2024/isprs-archives-XLVIII-2-W8-2024-431-2024.pdf).

## Files

The scripts and how to run them: [../README.md](../README.md#the-scripts).

| File | Content |
|---|---|
| `results/*.csv` | the numbers of our own run, also those that cannot be repeated here |
| `results/outline_points.npz` | the 80,286 points of the outline test inside the box: photo, place on the toy and errors of the three models, in hundredths of a millimetre. [`error_panels.py`](../../code/render/error_panels.py) draws them |
| `results/*.png` | the pictures on this page |
| `scan_boxes.json` | which part of the toy each LiDAR close-up covers |
| `background_triangles.json` | triangles of the photo meshes that are not the toy: webs towards the table and scraps of it |
| `meshes.py`, `charts.py` | not scripts; the others import them |
