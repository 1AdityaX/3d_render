plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.roomsplat.capture"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.roomsplat.capture"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        // First-run defaults for Settings. Override without editing this file: ./gradlew assembleDebug -PROOM_SPLAT_API_KEY=...
        val apiUrl = providers.gradleProperty("ROOM_SPLAT_API_URL").getOrElse("https://adityakb2005--room-splat-api.us-east.modal.run")
        val apiKey = providers.gradleProperty("ROOM_SPLAT_API_KEY").getOrElse("")
        buildConfigField("String", "API_URL", "\"$apiUrl\"")
        buildConfigField("String", "API_KEY", "\"$apiKey\"")
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")   // installable straight away; use your own key for the Play Store
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.06.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core:1.7.8")
    implementation("androidx.activity:activity-compose:1.12.4")
    implementation("androidx.core:core-ktx:1.17.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.10.0")
    implementation("com.google.ar:core:1.57.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")   // the android.jar on the test classpath only has stubs
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
}
