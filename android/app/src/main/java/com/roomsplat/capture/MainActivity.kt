package com.roomsplat.capture

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import com.roomsplat.capture.ui.CaptureScreen
import com.roomsplat.capture.ui.GuideScreen
import com.roomsplat.capture.ui.HomeScreen
import com.roomsplat.capture.ui.RoomScanTheme
import com.roomsplat.capture.ui.ScanScreen
import com.roomsplat.capture.ui.SettingsScreen
import com.roomsplat.capture.ui.TourScreen

private sealed interface Screen {
    data object Home : Screen
    data object Guide : Screen
    data class Settings(val from: Screen) : Screen
    data object Capture : Screen
    data class Detail(val id: String) : Screen
    data class Tour(val id: String) : Screen
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(SystemBarStyle.dark(Color.TRANSPARENT), SystemBarStyle.dark(Color.TRANSPARENT))
        val app = application as RoomScanApp
        val store = app.store
        setContent {
            RoomScanTheme {
                // a first-time user gets the guide before anything else
                var screen by remember { mutableStateOf<Screen>(if (app.settings.guideSeen) Screen.Home else Screen.Guide) }
                when (val s = screen) {
                    Screen.Home -> HomeScreen(
                        store, app.tours,
                        onNewScan = { screen = Screen.Capture },
                        onOpen = { screen = Screen.Detail(it) },
                        onGuide = { screen = Screen.Guide },
                        onSettings = { screen = Screen.Settings(s) },
                    )
                    Screen.Guide -> {
                        fun leave(to: Screen) {
                            app.settings.guideSeen = true
                            screen = to
                        }
                        GuideScreen("Start scanning", onDone = { leave(Screen.Capture) }, onClose = { leave(Screen.Home) })
                    }
                    is Screen.Settings -> SettingsScreen(
                        app.settings,
                        onSaved = app.tours::resumeAll,
                        onBack = { screen = s.from },
                    )
                    Screen.Capture -> CaptureScreen(
                        store,
                        onClose = { screen = Screen.Home },
                        onSaved = { screen = Screen.Detail(it) },
                    )
                    is Screen.Detail -> ScanScreen(
                        store, app.tours, app.settings, s.id,
                        onBack = { screen = Screen.Home },
                        onTour = { screen = Screen.Tour(s.id) },
                        onSettings = { screen = Screen.Settings(s) },
                        onRescan = { screen = Screen.Capture },
                    )
                    is Screen.Tour -> TourScreen(
                        store.get(s.id)?.tour,
                        onBack = { screen = Screen.Detail(s.id) },
                    )
                }
            }
        }
    }
}
