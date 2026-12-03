# NEMA Incineration DSS for Android

This Android app wraps the production NEMA Incineration DSS website in a native
WebView. Login, data, prediction logic, charts, reports, and workflow remain in
the hosted application; the APK requires an internet connection.

The wrapper supports the existing dataset file picker, persistent web cookies,
Android back navigation, and report downloads.

## Build a debug APK

From this directory, with Android SDK and Java 17 installed:

```powershell
.\gradlew.bat assembleDebug
```

The installable APK is written to:

`app\build\outputs\apk\debug\app-debug.apk`

To install on a USB-connected Android device with USB debugging enabled:

```powershell
& "$env:ANDROID_SDK_ROOT\platform-tools\adb.exe" install -r app\build\outputs\apk\debug\app-debug.apk
```

This debug APK is intended for direct installation/testing. Google Play
distribution requires a release signing key and a separately signed release APK.
