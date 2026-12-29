package com.chessar.offline.engine

/**
 * JNI bridge to the embedded Stockfish 17 C++ engine (libstockfish_jni.so).
 */
object StockfishNative {
    @Volatile
    private var loaded = false

    fun ensureLoaded() {
        if (!loaded) {
            synchronized(this) {
                if (!loaded) {
                    System.loadLibrary("stockfish_jni")
                    loaded = true
                }
            }
        }
    }

    external fun nativeStart(): Boolean
    external fun nativeSendCommand(command: String)
    external fun nativeReadLine(): String?
    external fun nativeStop()
}
