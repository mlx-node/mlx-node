#!/usr/bin/env node

import pkgJson from '../package.json' with { type: 'json' };

const args = process.argv.slice(2);
const command = args[0];
const subcommand = args[1];

function printHelp() {
  console.log(`
mlx - MLX-Node CLI v${pkgJson.version}

Usage:
  mlx <command> [options]

Commands:
  download model     Download a model from HuggingFace
  download dataset   Download a dataset from HuggingFace
  convert            Convert model weights to MLX format
  calibrate          Calibrate FP8 activation amax for --q-recipe nvidia models
  eval               Score a checkpoint's output quality against a bf16 teacher
  dictate            Clean up, translate or rewrite speech and text
  tts                Stream speech to a device or WAV file
  rerank             Rank documents by query relevance
  redact             Redact PII from text using a privacy-filter model
  serve              Serve local models over an Anthropic/OpenAI-compatible API
  launch claude      Start a local server and spawn Claude Code pointed at it
  agent              Start MLX Agent, the local coding agent for mlx-node (fully offline)
  delegate           Run the local agent with a prompt and exit

Options:
  -h, --help         Show this help message
  -v, --version      Show version number

Examples:
  mlx download model -m Qwen/Qwen3-0.6B
  mlx download dataset -d openai/gsm8k
  mlx convert -i ~/.mlx-node/models/qwen3-0.6b -o ~/.mlx-node/models/qwen3-0.6b-mlx -d bf16
  mlx calibrate -i ./qwen3.6-27b-nvidia-mxfp4-mlx --dataset ~/.cache/nvidia-calib/cnn_nemotron_v2_calib.jsonl
  mlx eval score --model ./qwen3.8-27b-nvfp4-mlx --cache /tmp/teacher-27b
  mlx redact -m .cache/models/privacy-filter -i input.txt -o redacted.txt
  mlx serve --port 8080
  mlx launch claude
  mlx agent
  mlx agent -c
`);
}

async function main() {
  if (!command || command === '--help' || command === '-h') {
    printHelp();
    return;
  }

  if (command === '--version' || command === '-v') {
    console.log(pkgJson.version);
    return;
  }

  switch (command) {
    case 'delegate': {
      const { run } = await import('./commands/delegate.js');
      await run(args.slice(1));
      break;
    }
    case 'download': {
      // Delegate the whole arg list to the download dispatcher; the token is a
      // download-wide credential, so flags like `--set-token` are handled
      // there rather than being interpreted as a subcommand at this level.
      const { run } = await import('./commands/download.js');
      await run(args.slice(1));
      break;
    }

    case 'convert': {
      const rest = args.slice(1);
      const { run } = await import('./commands/convert.js');
      await run(rest);
      break;
    }

    case 'calibrate': {
      const rest = args.slice(1);
      const { run } = await import('./commands/calibrate.js');
      await run(rest);
      break;
    }

    case 'eval': {
      const rest = args.slice(1);
      const { run } = await import('./commands/eval.js');
      await run(rest);
      break;
    }

    case 'rerank': {
      const { run } = await import('./commands/rerank.js');
      await run(args.slice(1));
      break;
    }

    case 'dictate': {
      const { run } = await import('./commands/dictate.js');
      await run(args.slice(1));
      break;
    }

    case 'tts': {
      const { run } = await import('./commands/tts.js');
      await run(args.slice(1));
      break;
    }

    case 'redact': {
      const rest = args.slice(1);
      const { run } = await import('./commands/redact.js');
      await run(rest);
      break;
    }

    case 'agent': {
      const { run } = await import('./commands/agent/index.js');
      await run(args.slice(1));
      break;
    }

    case 'serve': {
      const { run } = await import('./commands/serve.js');
      await run(args.slice(1));
      break;
    }

    case 'launch': {
      const rest = args.slice(2);
      if (!subcommand || subcommand === '--help' || subcommand === '-h') {
        console.log(`
Usage:
  mlx launch claude     Start a local server and spawn Claude Code pointed at it

Run mlx launch <subcommand> --help for more information.
`);
        return;
      }
      if (subcommand === 'claude') {
        const { run } = await import('./commands/launch-claude/index.js');
        await run(rest);
      } else {
        console.error(`Unknown launch subcommand: ${subcommand}`);
        console.error('Available: claude');
        process.exit(1);
      }
      break;
    }

    default:
      console.error(`Unknown command: ${command}`);
      printHelp();
      process.exit(1);
  }
}

main().catch((error) => {
  // The message of these errors is a full sentence for the user; a stack adds nothing.
  if (error instanceof Error && ['ModelsDirUnavailableError', 'DictateError'].includes(error.name))
    console.error(error.message);
  else console.error(error);
  process.exit(1);
});
