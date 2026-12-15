# Cloud provider acceptance

Use the same public immutable Linux amd64 image and pinned trainer where possible. A passing GitHub build verifies container startup, access control, and a local mounted directory. It does not verify a provider's proxy, GPU, storage semantics, or billing.

| Provider | Storage to verify before training | Browser access and launch status |
| --- | --- | --- |
| Runpod | Explicitly select a dedicated network volume in its Secure Cloud datacenter. Record its identity. The volume size and `/workspace` in the template alone do not select a network volume; a local Pod disk can also appear there and pass a restart test. | Use the provider HTTPS proxy, verify signed-in access and denied anonymous access from outside the Pod. |
| Vast.ai | Override the volume destination to `/workspace` rather than the quick-add default `/data`. Confirm a host with the attached volume was selected; do not promise cross-host portability. | Keep raw gateway port 8080 off the public network. Test privately over an SSH tunnel first; a public one-click listing needs verified authenticated HTTPS. |
| Spheron Con (next candidate) | Use a same-region persistent Con volume at `/workspace`, not only the container disk. Verify owner UID 10001, checkpoint I/O and stop/start semantics. | Use Custom image with the shared digest and private SSH forwarding for the first test. Public shareable custom templates and secure browser ingress are not verified. |
| Podstack (research only) | Confirm support for the image, compatible NVIDIA host, shared volume, and exact mount before testing. | Saved templates are documented for use within a team; the public catalog is Podstack-maintained. Do not promise a self-published public launch link. |

## Before any chargeable test

- Confirm price, storage cost, intended account, and authorization. Use synthetic data and public or already-authorized weights only. Where practical, stage public starter weights before GPU rental; verify available disk space against model and checkpoint sizes.
- Check the host driver meets the CUDA version used in the exact digest, verify the GPU is available to PyTorch, and verify the app's database and output directories are on the selected mount.
- Generate a unique per-instance password using provider secrets. No passwords, dataset contents, or credentials in the image, template, launch link, or receipts.
- Train a short synthetic LoRA, stop at a checkpoint, and finish after restart. Check the restored queue, optimizer history, export and filesystem lock. Copy the test export and compact evidence out before destroying the test instance. For Runpod portability, stop the original Pod and reattach the same network volume to a second Pod; do not infer portability from restarting the first.
- Stop chargeable compute after the check and verify retained storage costs separately. Do not promise a public one-click launch until it works from a new user's perspective.

## Attribution

- Runpod Pod template creator rewards are compute credits; the cash affiliate program is separate.
- For Vast cash eligibility, confirm the eligible dedicated THM referral account before sharing, and keep private rentals on the test rental account. In My Templates, use **Copy Referral Link** and verify both template and referral attribution. Existing customers' use alone doesn't create referral commissions.
- Spheron's cash path is separate referral attribution with a payout threshold, not a payment for template use. Do not enroll or accept provider terms as part of a deployment check.

Provider references: [Runpod storage](https://docs.runpod.io/pods/storage/types), [Vast volumes](https://docs.vast.ai/guides/instances/storage/volumes), [Vast referrals](https://docs.vast.ai/guides/reference/referral-program), [Spheron Con volumes](https://docs.spheron.network/connecting/volume-mounting/spheron-con), [Podstack templates](https://docs.podstack.ai/docs/quickpod/templates/).
