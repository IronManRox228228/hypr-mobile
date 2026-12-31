package com.google.ai.edge.gallery.runtime.npufiles

/**
 * Whether a loaded "CPU + NPU" model should be loaded again: it was loaded without the NPU files,
 * they are there now, and no reply is being written.
 */
fun shouldReloadForNpu(loadedWithoutFiles: Boolean, filesReady: Boolean, replying: Boolean): Boolean =
  loadedWithoutFiles && filesReady && !replying
