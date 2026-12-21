// No secrets in this file - both scripts below source pod-a100/.env
// themselves (see run-haru-4b-native.sh / run-ditto-talkinghead-native.sh),
// the same single file services/*/Dockerfile's docker-compose path reads.
// Safe to commit as-is.
//
// Usage on the pod, from pod-a100/:
//   cp .env.example .env && chmod 600 .env   # fill in INTERNAL_API_KEY once
//   pm2 start ecosystem.config.js
//   pm2 save                     # persist the process list
//   pm2 startup                  # prints a command to run once, so pm2
//                                 # resurrects these on pod reboot
//   pm2 logs haru-4b
//   pm2 logs ditto-talkinghead
//   pm2 status

module.exports = {
  apps: [
    {
      name: "haru-4b",
      script: "./run-haru-4b-native.sh",
      interpreter: "bash",
      cwd: __dirname,
      autorestart: true,
      max_restarts: 10,
      // vllm serve can take minutes to load the model before it's actually
      // ready - don't let pm2 call this a crash-loop during that window.
      min_uptime: "5m",
    },
    {
      name: "ditto-talkinghead",
      script: "./run-ditto-talkinghead-native.sh",
      interpreter: "bash",
      cwd: __dirname,
      autorestart: true,
      max_restarts: 10,
      min_uptime: "2m",
    },
  ],
};
