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
import com.roomsplat.capture.ui.HomeScreen
import com.roomsplat.capture.ui.RoomScanTheme
import com.roomsplat.capture.ui.ScanScreen
import com.roomsplat.capture.ui.TourScreen

private sealed interface Screen {
    data object Home : Screen
    data object Capture : Screen
    data class Detail(val id: String) : Screen
    data class Tour(val id: String) : Screen
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(SystemBarStyle.dark(Color.TRANSPARENT), SystemBarStyle.dark(Color.TRANSPARENT))
        val store = ScanStore(applicationContext)
        setContent {
            RoomScanTheme {
                var screen by remember { mutableStateOf<Screen>(Screen.Home) }
                when (val s = screen) {
                    Screen.Home -> HomeScreen(
                        store,
                        onNewScan = { screen = Screen.Capture },
                        onOpen = { screen = Screen.Detail(it) },
                    )
                    Screen.Capture -> CaptureScreen(
                        store,
                        onClose = { screen = Screen.Home },
                        onSaved = { screen = Screen.Detail(it) },
                    )
                    is Screen.Detail -> ScanScreen(
                        store, s.id,
                        onBack = { screen = Screen.Home },
                        onTour = { screen = Screen.Tour(s.id) },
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
