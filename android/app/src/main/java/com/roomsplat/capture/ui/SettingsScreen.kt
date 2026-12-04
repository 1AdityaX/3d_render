package com.roomsplat.capture.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import com.roomsplat.capture.BuildConfig
import com.roomsplat.capture.Settings
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull

/** Where scans are sent to become tours. [onSaved] runs after a change was stored, [onBack] on leaving either way. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(settings: Settings, onSaved: () -> Unit, onBack: () -> Unit) {
    BackHandler(onBack = onBack)
    var url by remember { mutableStateOf(settings.apiUrl) }
    var key by remember { mutableStateOf(settings.apiKey) }
    var keyShown by remember { mutableStateOf(false) }
    val valid = url.trim().toHttpUrlOrNull() != null
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Settings", fontWeight = FontWeight.SemiBold) },
                navigationIcon = { IconButton(onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back") } },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
            )
        },
    ) { pad ->
        Column(
            Modifier.fillMaxSize().padding(pad).imePadding().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text("3D tour server", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Text(
                "Scans are sent to this server, which builds the 3D tour and sends it back. Whoever runs the server gives you the key.",
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            OutlinedTextField(
                url, { url = it }, Modifier.fillMaxWidth(),
                label = { Text("Server address") },
                isError = !valid,
                supportingText = { if (!valid) Text("Enter a web address that starts with https://") },
                singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
            )
            OutlinedTextField(
                key, { key = it }, Modifier.fillMaxWidth(),
                label = { Text("API key") },
                supportingText = { if (key.isBlank()) Text("Needed to create 3D tours") },
                singleLine = true,
                visualTransformation = if (keyShown) VisualTransformation.None else PasswordVisualTransformation(),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                trailingIcon = { TextButton({ keyShown = !keyShown }) { Text(if (keyShown) "Hide" else "Show") } },
            )
            Button(
                {
                    settings.apiUrl = url.trim().trimEnd('/')
                    settings.apiKey = key.trim()
                    onSaved()
                    onBack()
                },
                Modifier.fillMaxWidth().height(52.dp),
                enabled = valid,
            ) { Text("Save", fontWeight = FontWeight.SemiBold) }
            if (url != BuildConfig.API_URL) {
                TextButton({ url = BuildConfig.API_URL }, Modifier.fillMaxWidth()) { Text("Use the standard address") }
            }
        }
    }
}
