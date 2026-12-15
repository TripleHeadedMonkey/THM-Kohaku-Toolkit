# Vast.ai template draft

Status: not published or tested on Vast.ai. This draft uses the same Toolkit and pinned trainer as the Runpod preview. Use the verified Linux amd64 CUDA 13 image by digest once it is in a public registry.

## Deployment contract

- Select one compatible NVIDIA GPU, with 24 GB VRAM as the initial validation target and a driver compatible with the image's CUDA runtime. Confirm offer cost and availability before launch.
- Give the instance a dedicated persistent workspace. Verify the volume mounted at `/workspace` allows UID 10001 to write the app data directory, and does not contain a live queue or another running instance's data.
- For the private smoke test, reach internal port 8080 through SSH local forwarding or an authenticated TLS proxy. Do not publish raw port 8080. The app still requires a fresh per-instance `THM_UI_PASSWORD` (at least 24 characters); never bake it into the image, check it into source, or save it in a public template. Bind any client-side SSH forwarding to loopback.
- Use [Vast's Instance Portal configuration](https://docs.vast.ai/guides/templates/advanced-setup) as the candidate for one-click HTTPS access. The portal is part of Vast's base-image tooling; the current Toolkit image does not include it. Validate a thin Vast-specific adapter or an equivalent authenticated HTTPS ingress rather than assuming `PORTAL_CONFIG` alone enables it. Keep the trainer and UI build shared.

## Before making the listing public

1. Verify the template starts the shared release digest and shows an empty, isolated queue.
2. Check the HTTPS link rejects unauthenticated access and accepts a valid fresh login without exposing an unencrypted alternate path. Check state persists across a restart.
3. Run one synthetic MOSS Base LoRA job, then continue from a checkpoint and verify the export. Verify that destroying the test instance stops compute billing and review any retained storage separately.
4. Publish under the authorized THM account and verify the share link includes attribution to that account. The public listing can be useful to existing users, but only qualifying new customers referred through the link generate earnings. For cash payouts, use a qualifying dedicated referral account under [Vast's referral rules](https://docs.vast.ai/guides/reference/referral-program). No account or instance is created by this draft.
