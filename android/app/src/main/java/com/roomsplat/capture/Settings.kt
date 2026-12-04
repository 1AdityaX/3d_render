package com.roomsplat.capture

import android.content.Context
import androidx.core.content.edit

/** What the user has set: where the server is, the key for it, and whether the guide was shown. */
class Settings(context: Context) {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)

    var apiUrl: String
        get() = prefs.getString("api_url", null) ?: BuildConfig.API_URL
        set(value) = prefs.edit { putString("api_url", value) }

    var apiKey: String
        get() = prefs.getString("api_key", null) ?: BuildConfig.API_KEY
        set(value) = prefs.edit { putString("api_key", value) }

    var guideSeen: Boolean
        get() = prefs.getBoolean("guide_seen", false)
        set(value) = prefs.edit { putBoolean("guide_seen", value) }
}
