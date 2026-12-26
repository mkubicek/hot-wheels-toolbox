# Photo capture with live guidance

A small web app for taking photos for a 3D model. You open a page on your phone and walk round the object. The computer finds out where the phone is, and the page says where to go next: "A step to your right", "Raise the phone". A 3D model on the screen turns to the next view. When the phone is in the right place, the photo takes itself. Parts of the model get their colour as soon as the photos show them well.

Afterwards Apple's Object Capture turns the photos into a 3D model (`tools/recon.swift`).

We made it because we needed the same views of two copies of one toy. The 108 photos of track B were taken with it. It works with other objects too.

The app has one weak spot you should know at once: **it only recognises an object it has already seen.** So you first need 60 or more normal photos and a first 3D model made from them. That pays off if you want a complete set of photos, or the same set of several copies.

## Try it without a phone

This takes about 10 minutes. You need [uv](https://docs.astral.sh/uv/). It gets Python and all packages by itself.

```sh
cd code/capture

# 60 rendered photos of a painted track, and the model that Object Capture would make from them
uv run test/pretend_photos.py ~/try/first
# what can be recognised on it
uv run tools/make_map.py ~/try/first/photos ~/try/first/model --name track --width-mm 985 --out ~/try/track
# which photos we want
uv run tools/build_guide.py ~/try/track/object.json --out ~/try/guide
# a pretend person with a pretend phone walks round it and does what the page says
uv run --with playwright==1.66.1 playwright install chromium
uv run test/pretend_phone.py --guide ~/try/guide --out ~/try/walk
```

The last command prints every instruction of the page and saves screenshots in `~/try/walk`. If you have Chrome or Chromium already, skip the line with `install` and give the path of the program with `--browser`.

You can also open the page yourself: `uv run server.py --guide ~/try/guide --data ~/try/app`. It shows the model and the plan, but there is no real object it could find.

## Use it with your own object

You need a Mac with Apple silicon for Object Capture (macOS 14 or newer, `xcode-select --install`), a phone, and an object that keeps still. Everything goes into one folder outside of this repository, here `~/my-capture`.

1. **First photos.** Put the object on an empty table. Take 60 or more photos with the normal camera app: main lens, no zoom, phone upright, all round, from three heights. Copy them to `~/my-capture/first`.
2. **First model.**
   ```sh
   swiftc -O -parse-as-library tools/recon.swift -o ~/my-capture/recon
   ~/my-capture/recon ~/my-capture/first ~/my-capture/first-model reduced
   ```
3. **Map.** Measure the largest width of the object, seen from above, with a ruler. Photos alone have no size.
   ```sh
   uv run tools/make_map.py ~/my-capture/first ~/my-capture/first-model --name mug --width-mm 120 --out ~/my-capture/mug
   ```
4. **Guide.** You can first add places for close-ups to `object.json`. The head of `tools/build_guide.py` explains all settings, [objects/jfd12.json](objects/jfd12.json) is an example.
   ```sh
   uv run tools/build_guide.py ~/my-capture/mug/object.json --out ~/my-capture/guide
   ```
5. **Photos.** Start the app, scan the QR code with the phone, tap Start and follow the page. Before you stop the app with Ctrl-C, leave the page open until it no longer says "Now sending the full-size photos".
   ```sh
   uv run server.py --data ~/my-capture
   ```
   For several copies of the same object add `--items A,B`. One map is enough for all of them.
6. **Final model.** Now with all photos and more detail:
   ```sh
   ~/my-capture/recon ~/my-capture/photos/A ~/my-capture/model full
   ```

If you own a JFD12: start at step 1 with your own track. Our map is not here, because it was made from private photos.

## How the phone connects

- Phone and computer must be in the same network, for example your Wi-Fi. Guest networks often keep devices apart.
- The app prints an address like `https://<your computer>:8443/<access key>/` and the same as a QR code. If it finds no address, give your own with `--address`. If the port is taken, use `--port`.
- The browser warns you about the certificate. That is expected: the camera works only on encrypted pages, and the computer has made the certificate itself. Compare the address with the one in your terminal, then go on. In Safari: Show Details, visit this website. In Chrome: Advanced, Proceed.
- Allow the camera and the motion sensors. Without the sensors it works too, just less smoothly.
- The Mac may ask whether Python may accept connections. Allow it.
- If the browser cannot use the camera, take photos with the camera app and tap "Use photos from the library".

## What is stored where

| Place | Content |
|---|---|
| `<data>/photos/A/` | the photos, unchanged: JPEG, HEIC or PNG. Photos from the library can also hold the time and place where they were taken. |
| `<data>/photos/A/not-used/` | blurry photos and those you removed. The app never deletes a photo. |
| `<data>/work/A/shots.json` | what is known about each photo: position, sharpness, finished views |
| `<data>/private/` | access key, certificate, QR code. Never share this folder. |
| phone | full-size photos wait in the storage of the browser until they are sent, then they are deleted there |

`<data>` is the folder you give with `--data`. The app refuses a data folder inside this repository.

**Photos stay on your computer.** The app sends nothing to the internet, and the page loads nothing from it. Only uv goes online, to get the packages. Object Capture also works on your Mac alone.

## The files

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `server.py` | the app | a guide folder | yes. It finds the phone only with a map from your own photos. |
| `tools/build_guide.py` | plans the views, works out what each of them shows, makes a light model for the page | object file and 3D model | yes: `uv run tools/build_guide.py objects/jfd12.json --out <folder>` |
| `tools/make_map.py` | makes the map: spots on the object that can be recognised | photos and their model from `recon.swift` | yes, with pretend photos |
| `tools/recon.swift` | photos to 3D model with Object Capture | photos, Mac with Apple silicon | yes, with pretend photos |
| `tools/mapper.py` | finds the camera positions a second way, with COLMAP; measures the lens | photos | yes, with pretend photos |
| `test/pretend_photos.py` | renders photos of a painted track | `models/photo_mesh_A.glb` | yes |
| `test/pretend_phone.py` | tests the whole app in a browser | a guide made from pretend photos, Chromium | yes |
| `test/check_server.py` | tries what the server must refuse | any guide folder | yes |

Not started by themselves: `engine.py` (checks each photo), `guide.py` (finds positions, knows the views), `geometry.py` (camera calculations and the constants of the lens), `test/running_server.py`, and the page in `page/`: `app.js` (main part), `position.js` (pictures and motion sensors together), `advice.js` (the instructions), `scene.js` (draws the model), `storage.js`, `vectors.js`.

Each Python script lists its packages in its first lines, `uv run` reads them there. The app also needs `openssl`, which macOS and most Linux systems have.

## How it works

1. **Map.** Striking spots in the first photos (SIFT features) are followed along the line of sight to the surface of the first model. A spot counts if at least two photos agree on it.
2. **Position.** The page sends a few small pictures per second. The computer compares them with the map and works out where the phone is. The motion sensors fill the gaps in between.
3. **Plan.** Three rounds at different heights, then close-ups. The program picks the close-ups itself, until each part of the surface is seen from about five directions.
4. **Shutter.** The photo is taken when angle, distance and aim fit and the phone is calm.
5. **Check.** Each photo is tested for blur, placed, and counted for all views it fulfils. A light copy (same number of pixels, stronger compression) is sent first, so the answer comes fast. The original follows when nothing else is going on.

## What was tested

This folder is a cleaned-up version of the app we used. The method is the same. All tests ran on one Mac (M3 Max, macOS 26) with rendered photos, see `test/pretend_photos.py`.

| Test | Result |
|---|---|
| Old and new program with the same 60 photos and 120 live pictures | same positions, same sharpness, same finished views |
| Old and new guide from the same model and map | all numbers equal |
| Old and new page side by side, 4 cases in three window shapes | same picture, mean difference 0.01 of 255 |
| Whole app with the pretend phone | all 76 views in 6 minutes with 79 photos. Positions were right to 0.5 mm (median) and 2.1 mm (worst). |
| The same without motion sensors, with sensors turned by 90 and 270 degrees, with an object of 20 cm | 6 to 8 views each, no problems |
| Object Capture with 60 photos, as JPEG and as HEIC | all 60 placed, positions right to 0.1 mm |
| Lens measured with `mapper.py` | 1.0191 and 0.0105, the true values are 1.0192 and 0.0102 |
| `check_server.py` | 67 checks, all good |
| Page in Chromium and in WebKit, the engine of Safari | works in both |

**Not tested:** this version with a real phone and real photos, Linux, Windows.

The plan from `objects/jfd12.json` has 90 views, as many as the plan we used. The 52 wide ones are identical. Most of the close-ups are a few centimetres off, because the program draws random points to find them.

## Security

The app is made for your own network, for as long as you take photos. Do not open it to the internet.

Fixed while cleaning up:

- Live pictures were unpacked before their size was checked. A tiny file can unpack into a gigantic picture. Now the size is read first.
- 90 MB were allowed for every request. Now each kind has its own limit: 2 MB for a live picture, 90 MB for a photo.
- Some broken files cut the connection, and the phone sent them again for ever. Now every file is opened before it is saved, and the phone always gets an answer. The same goes for requests with a nonsense length.
- If the computer could not write (disk full, no permission), the phone threw its photo away. Now it keeps the photo and sends it again after a reload. A photo that arrives only in part is not kept under its normal name.
- Photos waiting on the phone could go into the folder of another object, if the app was started with a new data folder. Now the page sends only the photos of the folder it was opened with.
- PNG and HEIC photos from the library and blurry photos never arrived in full size.
- Text from the page went to the terminal as it came. Now control characters are taken out.
- The certificate was not renewed after its 90 days, and its key could be read by other users of the computer for a moment.
- Photo numbers could start again at 1 and overwrite older photos, if the work folder was lost.
- The QR code with the access key was stored next to the program. Now it is in the private folder.
- The page allows no script from anywhere else, and none inside its HTML.

What remains:

- The access key is part of the address, so it stays in the history of the phone's browser. Whoever has it and is in your network can send photos and mark photos as not used. Nobody can look at photos through the app. For a new key delete `key.txt` in the private folder and start again, but only when no photo is waiting on the phone.
- The certificate is self-signed. The browser cannot confirm that it talks to your computer.
- There is no limit for the number of requests. Checking a photo with a large map can take 1 to 2 GB of memory.

## Known weak points

- Plain or shiny surfaces have too few spots to recognise. The pretend photos have a much richer pattern than real plastic, so real photos will work less well. On such an object stick small pieces of tape on the plain stretches. Our own photos were taken without tape.
- The constants of the lens in `geometry.py` come from one phone with a 26 mm main camera. For another phone measure them with `tools/mapper.py`. The live picture must have the same 4:3 shape as the photos.
- The limits for "close enough" were found with an object that is 1 m wide. For others they are scaled with its size.
- A view marked with "Can't get there" stays skipped. To get it back, take its number out of `skipped` in `shots.json` and start again.
- If two copies stand in one picture, the closer one counts. Better cover the other one.
- If the Wi-Fi drops in the moment between a photo and the answer, the phone sends the photo again. Then it is there twice, and the first copy stays a light one.
- The page is in English only.

## What is not in here

The photos, the map made from them (it also shows parts of a room), the finished guide folder, keys and certificates.
