// LiteRT-LM's Kotlin API, compiled from the sources of the LiteRT-LM checkout next to this
// repository, with native libraries from the hypr-android workflow in jniLibs/arm64-v8a.
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.tasks.KotlinCompile

plugins { id("com.android.library") }

android {
  namespace = "com.google.ai.edge.litertlm"
  compileSdk { this.version = release(37) { minorApiLevel = 1 } }
  defaultConfig { minSdk = 31 }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_11
    targetCompatibility = JavaVersion.VERSION_11
  }
  sourceSets["main"].apply {
    kotlin.directories.add("../../../../LiteRT-LM/kotlin/java")
    jniLibs.directories.add("jniLibs")
  }
}

kotlin {
  compilerOptions {
    jvmTarget.set(JvmTarget.JVM_11)
    freeCompilerArgs.addAll("-Xskip-metadata-version-check")
  }
}

tasks.withType<KotlinCompile>().configureEach { exclude("**/example/**") }

// The dependencies of the published com.google.ai.edge.litertlm:litertlm-android:0.21.0. The first
// two supply libLiteRt.so and the GPU accelerator.
dependencies {
  api("com.google.ai.edge.litert:litert-ynnpack:2.5.0")
  api("com.google.ai.edge.litert:litert-gpu:2.5.0") {
    exclude(group = "com.google.ai.edge.litert", module = "litert")
  }
  api(libs.com.google.code.gson)
  api(libs.kotlin.reflect)
  api("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
}
