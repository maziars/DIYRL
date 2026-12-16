variable "DIYRL_SOURCE_URL" {
  default = null
}

target "native" {
  dockerfile = "docker/Dockerfile.gb10"
  args = { MEGATRON_COMMIT = "1dcf0dafa884ad52ffb243625717a3471643e087" }
  platforms  = ["linux/arm64"]
}

target "trainer" {
  context    = "."
  dockerfile = "Dockerfile"
  platforms  = ["linux/arm64"]
  contexts   = { native = "target:native" }
  args = {
    SLIME_IMAGE      = "native"
    DIYRL_SOURCE_URL = DIYRL_SOURCE_URL
  }
}
