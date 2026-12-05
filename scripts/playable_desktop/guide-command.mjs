import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { runInNewContext } from "node:vm";

const guide = resolve(process.argv[2]);
const source = readFileSync(guide, "utf8").match(/<script>([\s\S]+?)<\/script>/)[1];

function loadGuide(location, platform, canCopy = true) {
  let clipboard;
  const elements = {};
  const document = {
    getElementById(id) {
      return elements[id] ??= {
        value: "", handlers: {},
        addEventListener(event, handler) { this.handlers[event] = handler; },
        focus() {},
        select() { this.selected = true; },
      };
    },
    execCommand() { return false; },
  };
  const navigator = {
    userAgentData: { platform },
    clipboard: canCopy ? { async writeText(value) { clipboard = value; } } : undefined,
  };
  runInNewContext(source, { document, navigator, URL, location });
  return { elements, getClipboard: () => clipboard };
}

const platform = process.platform === "win32" ? "Windows" : "macOS";
const native = loadGuide(pathToFileURL(guide), platform);
assert.equal(native.elements.system.value, platform === "Windows" ? "windows" : "macos");
assert.equal(native.elements.copy.disabled, false);
await native.elements.copy.handlers.click();
assert.equal(native.getClipboard(), native.elements.command.value);

const windows = loadGuide(new URL("file:///C:/My%20Lab%27s%20%E6%B5%8B%E8%AF%95/Start-Here.html"), "Windows");
assert.equal(windows.elements.command.value, "py.exe -3.12 'C:\\My Lab''s 测试\\app\\launch.py'");
const network = loadGuide(new URL("file://server/share/folder/Start-Here.html"), "Windows");
assert.equal(network.elements.command.value, "py.exe -3.12 '\\\\server\\share\\folder\\app\\launch.py'");

const mac = loadGuide(new URL("file:///Users/me/Quoridor%20Lab%27s/Start-Here.html"), "Linux", false);
assert.equal(mac.elements.system.value, "");
assert.equal(mac.elements.copy.disabled, true);
mac.elements.system.value = "macos";
mac.elements.system.handlers.change();
assert.equal(mac.elements.command.value, "/bin/sh '/Users/me/Quoridor Lab'\"'\"'s/app/start.sh'");
await mac.elements.copy.handlers.click();
assert(mac.elements.command.selected && mac.elements.status.textContent.includes("Command+C"));

const hosted = loadGuide(new URL("https://example.com/Start-Here.html"), "Windows");
assert.equal(hosted.elements.copy.disabled, true);
assert.equal(hosted.elements.command.value, "");

process.stdout.write(native.getClipboard());
