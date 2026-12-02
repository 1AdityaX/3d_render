# Room to 3D tour

- `room_to_splat.ipynb`: the pipeline. It takes a room video or a scan from the app and makes a walkable Gaussian-splat tour (`.html`, `.sog`) and a room mesh (`.glb`). Run it on Google Colab with a T4 GPU; the first cell explains how.
- `android/`: Room Scan, the Android capture app.

## Room Scan (Android)

The app uses ARCore to track the phone while you walk round the room. It saves sharp photos at steady spacing, each with its camera position in metres. While you scan it shows:

- the tracked points;
- where photos were taken;
- a coverage ring for eye level and for looking down;
- warnings when you move too fast, the room is too dark, or you only turn on the spot.

Each scan can be exported as a zip for the notebook. The `.html` tour the notebook makes can then be added back to the scan and opened in the app.

The phone must support ARCore and have Google Play Services for AR installed. The app needs Android 8.0 or later.

Build and install, with a phone connected by USB and USB debugging switched on:

```sh
cd android
./gradlew installDebug          # or: ./gradlew assembleDebug, then copy app/build/outputs/apk/debug/app-debug.apk to the phone
```

The project can also be opened in Android Studio.
