# FLUX.3 Image Klein (black-forest-labs/flux-3-image-klein) on vLLM-Omni.
# Compose service "flux3-klein" (pod-a100). Copy this directory to move it to
# the H100 stack.
#
# v0.34.0 is the first vLLM-Omni release with FLUX.3 Klein support ("FLUX.3
# (Klein) with a native BF16 pipeline" in the v0.34.0 release notes,
# 2026-11-22). Pinned by multi-arch digest (amd64 + arm64), read from Docker
# Hub on 2026-12-10. Rolling back means restoring an earlier digest from git.
FROM vllm/vllm-omni:v0.34.0@sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791

COPY entrypoint.sh /opt/private-model-hosting/entrypoint.sh
RUN chmod 0555 /opt/private-model-hosting/entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/opt/private-model-hosting/entrypoint.sh"]
