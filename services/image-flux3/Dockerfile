# FLUX.3 Image Klein (black-forest-labs/flux-3-image-klein) on vLLM-Omni.
# Compose service "image-flux3"; hunyuan3d-2's text-to-3D path reaches it at
# http://image-flux3:8000 (IMAGE_BASE_URL).
#
# v0.34.0 is the first vLLM-Omni release with FLUX.3 Klein support ("FLUX.3
# (Klein) with a native BF16 pipeline" in the v0.34.0 release notes,
# 2026-11-22). Pinned by multi-arch digest (amd64 + arm64), read from Docker
# Hub on 2026-12-10. Rollback to Qwen Image 2.1 means restoring the previous
# v0.32.0 digest and entrypoint from git.
FROM vllm/vllm-omni:v0.34.0@sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791

COPY entrypoint.sh /opt/private-model-hosting/entrypoint.sh
RUN chmod 0555 /opt/private-model-hosting/entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/opt/private-model-hosting/entrypoint.sh"]
