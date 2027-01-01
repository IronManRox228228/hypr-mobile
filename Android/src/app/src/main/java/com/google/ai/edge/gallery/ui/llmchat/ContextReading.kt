package com.google.ai.edge.gallery.ui.llmchat

/** A conversation's tokens and limit, as its engine gives them. */
data class ContextReading(val tokens: Int?, val limit: Int?, val npuReads: Boolean)
