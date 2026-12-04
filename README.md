# Room to 3D tour

Scan a room with the phone, get a walkable 3D tour.

- `android/`: Room Scan, the Android app. It guides the scan, uploads it, shows progress and opens the tour.
- `roomsplat/`: the pipeline. Photos or a video in; a Gaussian-splat tour (`tour.html`, `room.sog`), a room mesh (`room.glb`) and a floor-plan picture out.
- `modal_app.py`: runs the pipeline on a [Modal](https://modal.com) GPU and serves the HTTP API the app talks to.
- `room_to_splat.ipynb`: the earlier Google Colab version of the pipeline. It is no longer updated.

## Pipeline

| Stage | File | What happens |
|---|---|---|
| 1. Frames | `roomsplat/frames.py` | Reads a scan zip, a photo folder or a video and keeps sharp, evenly spaced frames. |
| 2. Poses | `roomsplat/poses.py` | VGGT estimates each frame's camera position and a depth map. |
| 3. Scene | `roomsplat/refine_poses.py`, `roomsplat/scene.py` | COLMAP bundle adjustment sharpens the positions. The scene is then turned upright and scaled to metres. |
| 4. Training | `roomsplat/train.py` | gsplat trains the splat, then scores it on frames held out from training. |
| 5. Export | `roomsplat/export.py` | splat-transform compresses the splat into `room.sog` and the single-file viewer `tour.html`. |
| 6. Mesh | `roomsplat/mesh.py` | The splat's depth is fused into `room.glb` and `floorplan.jpg`. |

A scan from the app also carries the phone's lens calibration and sense of gravity, which stages 3 and 4 use. The phone's position tracking is used for the room's size only when it is steady enough. Scans through the ultra-wide lens have no position tracking (`"positions": false` in `transforms.json`), so their size comes from the pose model or the assumed camera height.

Settings are in `roomsplat/job.py`. `metrics.json` in the results records the settings used, timings, quality numbers and any warnings about the scan.

## Running it on Modal

One-time setup, after `pip install modal` and `modal setup`:

```sh
modal secret create room-splat API_KEY=<a long random text> HF_TOKEN=<Hugging Face token>
```

- `API_KEY` is the key the app must send.
- `HF_TOKEN` is optional. It gives access to the commercially usable weights, [VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial), once Meta has approved your request there. Without it the research-only VGGT-1B weights are used; `metrics.json` records which weights a result came from.

Process one scan or video from the command line; results land in `outputs/<name>/`:

```sh
modal run modal_app.py --input Room_1.zip
modal run modal_app.py --input room.mp4 --name hall --settings '{"train_steps": 7000}'
```

Put the API online for the app:

```sh
modal deploy modal_app.py
```

The first run builds the machine image, which compiles gsplat and takes about ten minutes. Jobs run on an L4 GPU by default. To use another, set `ROOM_SPLAT_GPU` when you run or deploy, for example `ROOM_SPLAT_GPU=L40S modal deploy modal_app.py`.

## API

Every request carries `Authorization: Bearer <API_KEY>`.

| Request | Purpose |
|---|---|
| `POST /scans` with `{"name", "frames", "bytes"}` | Create a scan. Returns its `id` and the `chunk_bytes` to upload in. |
| `PUT /scans/{id}/chunks/{index}` | Upload one piece of the scan zip. Sending a piece again replaces it. |
| `POST /scans/{id}/start` with `{"chunks"}` | Start the job once every piece is up. |
| `GET /scans/{id}` | Status, stage, progress, a plain-language message, warnings, and when done the file names and a few numbers. |
| `GET /scans/{id}/files/{name}` | Download a result. |
| `DELETE /scans/{id}` | Cancel the job and delete the scan. |

## Android app

The phone must support ARCore, have Google Play Services for AR, and run Android 8.0 or later.

The app scans with the widest back lens that is good enough. ARCore only drives the main (1x) lens, so a wider lens is used through Camera2, with the motion sensors giving each photo's tilt and turn. A lens is passed over if its photos are under 1440 px wide, it is wider than 125° (fisheye), the phone cannot correct its distortion, or it keeps less than half the 1x lens's detail per degree at training size. Before recording, a wide lens that needs more than 1/30 s at ISO 1600 is judged too dim and the app moves to the next lens, usually 1x with ARCore. The Lens button on the capture screen lists every lens with what it gains and loses.

Build and install, with a phone connected by USB and USB debugging switched on:

```sh
cd android
./gradlew installDebug -PROOM_SPLAT_API_KEY=<the API_KEY above>
```

Without `-PROOM_SPLAT_API_KEY` the key is entered in the app's Settings. The server address defaults to the deployed API and can be changed there too. The project can also be opened in Android Studio.
