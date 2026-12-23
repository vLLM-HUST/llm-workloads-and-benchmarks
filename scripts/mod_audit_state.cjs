"use strict";
const crypto = require("node:crypto");
const fs = require("node:fs");
const bytes = fs.readFileSync(0);
const key = Buffer.from(process.env.AUDIT_KEY, "base64");
if (process.argv[2] === "seal") {
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("aes-256-gcm", key, iv);
  const data = Buffer.concat([cipher.update(bytes), cipher.final()]);
  process.stdout.write(Buffer.concat([iv, cipher.getAuthTag(), data]));
} else if (process.argv[2] === "open") {
  const decipher = crypto.createDecipheriv("aes-256-gcm", key, bytes.subarray(0, 12));
  decipher.setAuthTag(bytes.subarray(12, 28));
  process.stdout.write(Buffer.concat([decipher.update(bytes.subarray(28)), decipher.final()]));
} else {
  throw new Error("Unknown inventory operation");
}
