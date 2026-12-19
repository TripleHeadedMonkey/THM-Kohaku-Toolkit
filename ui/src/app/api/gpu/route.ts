import { NextResponse } from 'next/server';
import { exec, execFile } from 'child_process';
import { kohakuPython } from '../../../../cron/kohakuRuntime';
import type { XpuDevice } from '@/types';
import { promisify } from 'util';
import os from 'os';

const execAsync = promisify(exec);

// Inventory, not telemetry. Cache the probe across UI polls.
let xpuProbe: Promise<XpuDevice[]> | undefined;
let xpuProbeExpires = 0;
function xpuInventory(): Promise<XpuDevice[]> {
  if (xpuProbe && Date.now() < xpuProbeExpires) return xpuProbe;
  xpuProbeExpires = Date.now() + 60_000;
  const code = [
    'import json, torch',
    'assert not torch.cuda.is_available() and torch.xpu.is_available(), "Separate XPU runtime needed"',
    'print(json.dumps([dict(index=i, name=torch.xpu.get_device_name(i), memoryMiB=int(torch.xpu.get_device_properties(i).total_memory // 1048576)) for i in range(torch.xpu.device_count())]))',
  ].join('\n');
  xpuProbe = new Promise((resolve, reject) => {
    execFile(kohakuPython(), ['-B', '-c', code], { timeout: 30_000, windowsHide: true }, (err, stdout) => {
      if (err) return reject(err);
      try {
        const devices = JSON.parse(stdout);
        if (!Array.isArray(devices) || !devices.length || !devices.every(d =>
          Number.isInteger(d.index) && d.index >= 0 && typeof d.name === 'string' && d.name &&
          Number.isInteger(d.memoryMiB) && d.memoryMiB > 0)) throw new Error('Invalid XPU inventory');
        resolve(devices);
      } catch (err) { reject(err); }
    });
  });
  return xpuProbe;
}

export async function GET() {
  if (process.env.KOHAKU_MOSS_ACCELERATOR === 'xpu') {
    try {
      return NextResponse.json({ accelerator: 'xpu', hasNvidiaSmi: false, gpus: [], xpuDevices: await xpuInventory() });
    } catch {
      return NextResponse.json({
        accelerator: 'xpu', hasNvidiaSmi: false, gpus: [], xpuDevices: [],
        error: 'No Intel XPU inventory from the selected worker. Check its PyTorch XPU environment.',
      });
    }
  }
  try {
    // Get platform
    const platform = os.platform();
    const isWindows = platform === 'win32';

    // Check if nvidia-smi is available
    const hasNvidiaSmi = await checkNvidiaSmi(isWindows);

    if (!hasNvidiaSmi) {
      return NextResponse.json({
        hasNvidiaSmi: false,
        gpus: [],
        error: 'nvidia-smi not found or not accessible',
      });
    }

    // Get GPU stats
    const gpuStats = await getGpuStats(isWindows);

    return NextResponse.json({
      hasNvidiaSmi: true,
      gpus: gpuStats,
    });
  } catch (error) {
    console.error('Error fetching NVIDIA GPU stats:', error);
    return NextResponse.json(
      {
        hasNvidiaSmi: false,
        gpus: [],
        error: `Failed to fetch GPU stats: ${error instanceof Error ? error.message : String(error)}`,
      },
      { status: 500 },
    );
  }
}

async function checkNvidiaSmi(isWindows: boolean): Promise<boolean> {
  try {
    if (isWindows) {
      // Check if nvidia-smi is available on Windows
      // It's typically located in C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe
      // but we'll just try to run it directly as it may be in PATH
      await execAsync('nvidia-smi -L');
    } else {
      // Linux/macOS check
      await execAsync('which nvidia-smi');
    }
    return true;
  } catch (error) {
    return false;
  }
}

async function getGpuStats(isWindows: boolean) {
  // Command is the same for both platforms, but the path might be different
  const command =
    'nvidia-smi --query-gpu=index,name,driver_version,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.free,memory.used,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,fan.speed --format=csv,noheader,nounits';

  // Execute command
  const { stdout } = await execAsync(command, {
    env: { ...process.env, CUDA_DEVICE_ORDER: 'PCI_BUS_ID' },
  });

  // Parse CSV output
  const gpus = stdout
    .trim()
    .split('\n')
    .map(line => {
      const [
        index,
        name,
        driverVersion,
        temperature,
        gpuUtil,
        memoryUtil,
        memoryTotal,
        memoryFree,
        memoryUsed,
        powerDraw,
        powerLimit,
        clockGraphics,
        clockMemory,
        fanSpeed,
      ] = line.split(', ').map(item => item.trim());

      return {
        index: parseInt(index),
        name,
        driverVersion,
        temperature: parseInt(temperature),
        utilization: {
          gpu: parseInt(gpuUtil),
          memory: parseInt(memoryUtil),
        },
        memory: {
          total: parseInt(memoryTotal),
          free: parseInt(memoryFree),
          used: parseInt(memoryUsed),
        },
        power: {
          draw: parseFloat(powerDraw),
          limit: parseFloat(powerLimit),
        },
        clocks: {
          graphics: parseInt(clockGraphics),
          memory: parseInt(clockMemory),
        },
        fan: {
          speed: parseInt(fanSpeed) || 0, // Some GPUs might not report fan speed, default to 0
        },
      };
    });

  return gpus;
}
