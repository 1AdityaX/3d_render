package com.roomsplat.capture

import android.app.Application

/** Holds what must outlive the screen: an upload keeps going when the activity is rebuilt or closed. */
class RoomScanApp : Application() {
    lateinit var settings: Settings
        private set
    lateinit var store: ScanStore
        private set
    lateinit var tours: TourJobs
        private set

    override fun onCreate() {
        super.onCreate()
        settings = Settings(this)
        store = ScanStore(this)
        tours = TourJobs(store, settings)
        tours.resumeAll()
    }
}
