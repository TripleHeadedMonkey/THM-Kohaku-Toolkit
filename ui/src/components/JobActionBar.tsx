import Link from 'next/link';
import { Eye, Trash2, Pen, Play, Pause, Cog, X } from 'lucide-react';
import { Button } from '@headlessui/react';
import { openConfirm } from '@/components/ConfirmModal';
import { Job } from '@prisma/client';
import { startJob, stopJob, deleteJob, getAvaliableJobActions, markJobAsStopped } from '@/utils/jobs';
import { startQueue } from '@/utils/queue';
import { Menu, MenuButton, MenuItem, MenuItems } from '@headlessui/react';
import { useState } from 'react';
import { Dialog, DialogBackdrop, DialogPanel, DialogTitle } from '@headlessui/react';
import type { ModelAssetKnob, ModelSetupResponse, PendingModelSetup } from '@/utils/jobs';

interface JobActionBarProps {
  job: Job;
  onRefresh?: () => void;
  afterDelete?: () => void;
  hideView?: boolean;
  className?: string;
  autoStartQueue?: boolean;
}

export default function JobActionBar({
  job,
  onRefresh,
  afterDelete,
  className,
  hideView,
  autoStartQueue = false,
}: JobActionBarProps) {
  const { canStart, canStop, canDelete, canEdit, canRemoveFromQueue } = getAvaliableJobActions(job);

  const [starting, setStarting] = useState(false);
  const [pending, setPending] = useState<PendingModelSetup | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const [selected, setSelected] = useState<Partial<Record<ModelAssetKnob, string>>>({});
  const [startError, setStartError] = useState('');
  const fields = {WEIGHTS: 'Transformer', TEXT_ENCODER: 'Text encoder', VAE: 'VAE'};
  const begin = async (response?: ModelSetupResponse) => {
    if (starting || !canStart) return;
    setStarting(true);
    setStartError('');
    try {
      const setup = await startJob(job.id, response);
      setPending(setup);
      setBrowsing(false);
      setSelected({});
      if (!setup) {
        if (autoStartQueue) await startQueue(job.gpu_ids);
        onRefresh?.();
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Could not start this job.';
      if (pending) setStartError(message);
      else alert(message);
    } finally {
      setStarting(false);
    }
  };

  if (!afterDelete) afterDelete = onRefresh;

  return (
    <div className={`${className}`}>
      {canStart && (
        <Button
          onClick={() => begin()}
          disabled={starting}
          aria-label="Start job"
          className={`ml-2 opacity-100`}
        >
          <Play />
        </Button>
      )}
      {pending && (
        <Dialog open onClose={() => !starting && setPending(null)} className="relative z-50">
          <DialogBackdrop className="fixed inset-0 bg-black/70" />
          <div className="fixed inset-0 grid place-items-center overflow-y-auto p-4">
            <DialogPanel className="w-full max-w-xl space-y-4 rounded bg-gray-800 p-5 text-gray-100">
              <DialogTitle className="text-lg font-semibold">MOSS model files are missing</DialogTitle>
              <p className="text-sm">Download only these public files ({(pending.modelAssets.reduce((n, asset) => n + asset.bytes, 0) / 1e9).toFixed(2)} GB total), or use files already on the machine running the Toolkit.</p>
              <ul className="space-y-2 text-sm">
                {pending.modelAssets.map(asset => (
                  <li key={asset.knob}>
                    <div className="break-all">{fields[asset.knob]}: {asset.path.split('/').pop()} ({(asset.bytes / 1e9).toFixed(2)} GB)</div>
                    {browsing && (
                      <select aria-label={fields[asset.knob]} value={selected[asset.knob] ?? ''}
                        onChange={e => setSelected({...selected, [asset.knob]: e.target.value})}
                        className="mt-1 w-full rounded bg-gray-900 p-2">
                        <option value="">Choose a file already on this server</option>
                        {(pending.browse?.[asset.knob] ?? []).map(file => <option key={file.path} value={file.path}>{file.label}</option>)}
                      </select>
                    )}
                  </li>
                ))}
              </ul>
              {browsing && (
                <p className="text-sm">Choices come from the configured models folder. <Link href={`/jobs/new?id=${job.id}`} className="underline">Edit the job</Link> to enter other existing paths on this machine. Nothing is uploaded.</p>
              )}
              {startError && <p role="alert" className="text-red-300">{startError}</p>}
              <div className="flex flex-wrap justify-end gap-2">
                <Button disabled={starting} className="rounded bg-gray-700 p-2" onClick={() => setPending(null)}>Cancel</Button>
                {browsing ? (
                  <Button disabled={starting || !pending.modelAssets.every(asset => selected[asset.knob])}
                    className="rounded bg-blue-700 p-2 disabled:opacity-40"
                    onClick={() => begin({selected, fingerprint: pending.fingerprint})}>Use existing files</Button>
                ) : (
                  <Button disabled={starting} className="rounded bg-gray-700 p-2"
                    onClick={() => setBrowsing(true)}>Browse for existing files</Button>
                )}
                <Button disabled={starting} className="rounded bg-blue-700 p-2"
                  onClick={() => begin({approved: pending.modelAssets.map(asset => asset.path), fingerprint: pending.fingerprint})}>Download missing files</Button>
              </div>
            </DialogPanel>
          </div>
        </Dialog>
      )}
      {canRemoveFromQueue && (
        <Button
          onClick={async () => {
            if (!canRemoveFromQueue) return;
            await markJobAsStopped(job.id);
            if (onRefresh) onRefresh();
          }}
          className={`ml-2 opacity-100`}
        >
          <X />
        </Button>
      )}
      {canStop && (
        <Button
          onClick={() => {
            if (!canStop) return;
            openConfirm({
              title: 'Stop Job',
              message: `Are you sure you want to stop the job "${job.name}"? You CAN resume later.`,
              type: 'info',
              confirmText: 'Stop',
              onConfirm: async () => {
                await stopJob(job.id);
                if (onRefresh) onRefresh();
              },
            });
          }}
          className={`ml-2 opacity-100`}
        >
          <Pause />
        </Button>
      )}
      {!hideView && (
        <Link href={`/jobs/${job.id}`} className="ml-2 text-gray-200 hover:text-gray-100 inline-block">
          <Eye />
        </Link>
      )}
      {canEdit && (
        <Link href={`/jobs/new?id=${job.id}`} className="ml-2 hover:text-gray-100 inline-block">
          <Pen />
        </Link>
      )}
      <Button
        onClick={() => {
          let message = `Are you sure you want to delete the job "${job.name}"? This will also permanently remove it from your disk.`;
          if (job.status === 'running') {
            message += ' WARNING: The job is currently running. You should stop it first if you can.';
          }
          openConfirm({
            title: 'Delete Job',
            message: message,
            type: 'warning',
            confirmText: 'Delete',
            onConfirm: async () => {
              if (job.status === 'running') {
                try {
                  await stopJob(job.id);
                } catch (e) {
                  console.error('Error stopping job before deleting:', e);
                }
              }
              await deleteJob(job.id);
              if (afterDelete) afterDelete();
            },
          });
        }}
        className={`ml-2 opacity-100`}
      >
        <Trash2 />
      </Button>
      <div className="border-r border-1 border-gray-700 ml-2 inline"></div>
      <Menu>
        <MenuButton className={'ml-2'}>
          <Cog />
        </MenuButton>
        <MenuItems anchor="bottom" className="bg-gray-900 border border-gray-700 rounded shadow-lg w-48 px-2 py-2 mt-4">
          <MenuItem>
            <Link href={`/jobs/new?cloneId=${job.id}`} className="cursor-pointer px-4 py-1 hover:bg-gray-800 rounded block">
              Clone Job
            </Link>
          </MenuItem>
          <MenuItem>
            <div
              className="cursor-pointer px-4 py-1 hover:bg-gray-800 rounded"
              onClick={() => {
                let message = `Are you sure you want to mark this job as stopped? This will set the job status to 'stopped' if the status is hung. Only do this if you are 100% sure the job is stopped. This will NOT stop the job.`;
                openConfirm({
                  title: 'Mark Job as Stopped',
                  message: message,
                  type: 'warning',
                  confirmText: 'Mark as Stopped',
                  onConfirm: async () => {
                    await markJobAsStopped(job.id);
                    onRefresh && onRefresh();
                  },
                });
              }}
            >
              Mark as Stopped
            </div>
          </MenuItem>
        </MenuItems>
      </Menu>
    </div>
  );
}
