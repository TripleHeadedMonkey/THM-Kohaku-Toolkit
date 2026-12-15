# Vast.ai template draft

Status: not published or tested on Vast.ai. Reuse the Toolkit and pinned trainer from the shared Linux amd64 runtime, but use a separate adapter image for the Vast listing. Pin both the shared runtime and Vast adapter tooling by digest. The Runpod image alone is not a Vast browser template.

## Deployment contract

- Select one compatible NVIDIA GPU, with 24 GB VRAM as the initial validation target and a driver compatible with the image's CUDA runtime. Confirm offer cost and availability before launch.
- Give the instance a dedicated persistent workspace. Verify the volume mounted at `/workspace` allows UID 10001 to write the app data directory, and does not contain a live queue or another running instance's data.
- Run THM through the adapter with `THM_GATEWAY_BIND=127.0.0.1`. For the private smoke test, reach internal port 8080 through SSH local forwarding or an authenticated TLS proxy. Do not publish raw port 8080. Vast automatically requests mappings for image `EXPOSE` metadata, including inherited port 8080, so omitting a manual `-p` alone does not protect it. A loopback-only listener is required even if a mapping exists. The app still requires a fresh per-instance `THM_UI_PASSWORD` (at least 24 characters); never bake it into the image, check it into source, or save it in a public template. Bind any client-side SSH forwarding to loopback.
- In [Vast template settings](https://docs.vast.ai/guides/templates/template-settings), the Docker entrypoint does not run in SSH or Jupyter launch modes. Use the [Vast external-image adapter pattern](https://github.com/vast-ai/base-image/blob/main/CONTRIBUTING.md#creating-an-external-image): Vast's managed boot starts an explicit supervised THM startup command. That command starts the shared THM entrypoint, forwards shutdown signals, and does not rebuild the trainer or UI. Verify the actual launch mode selected by the template link; a working manual Docker run is not enough.
- For public one-click use, configure [Instance Portal and Caddy](https://docs.vast.ai/guides/templates/advanced-setup) with a distinct HTTPS proxy port targeting loopback 8080. Do not use a direct portal link to the app port. Verify that the real browser link passes authentication and same-origin API checks, including a queue API request and an authenticated synthetic write. Set the validated HTTPS origin explicitly when needed; do not weaken THM's Basic auth or same-origin rules to make the adapter work. If the Portal proxy intercepts the Toolkit's authorization header, keep the listing private pending a tested proxy configuration.

## Before making the listing public

1. Verify the template starts the shared release digest and shows an empty, isolated queue.
2. Check the HTTPS link rejects unauthenticated access and accepts a valid fresh login without exposing an unencrypted alternate path. Check state persists across a restart.
3. Run one synthetic MOSS Base LoRA job, then continue from a checkpoint and verify the export. Verify that destroying the test instance stops compute billing and review any retained storage separately.
4. Publish under the authorized THM account and verify the share link includes attribution to that account. The public listing can be useful to existing users, but only qualifying new customers referred through the link generate earnings. For cash payouts, use a qualifying dedicated referral account under [Vast's referral rules](https://docs.vast.ai/guides/reference/referral-program). No account or instance is created by this draft.
