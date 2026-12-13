# Deep End: your own website and app, free

This folder is a complete website. Put it online for free with GitHub Pages, then install it as an app on your Mac and your Android phone.

## 1. Put it online (about 10 minutes, free)

1. Unzip this folder on your Mac.
2. Create a free account at https://github.com (skip this if you already have one).
3. Click **+** (top right) → **New repository**. Name it `deep-end`, set it to **Public**, and click **Create repository**. (GitHub's free plan only hosts websites from public repositories. Your progress and your AI key are never in the repository; they stay in your own browser.)
4. On the new repository page, click **uploading an existing file**. Drag in **every file from this folder** (not the folder itself), then click **Commit changes**.
5. Go to **Settings** → **Pages**. Under "Build and deployment", set **Source** to *Deploy from a branch*, **Branch** to `main` and the folder to `/ (root)`, then click **Save**.
6. Wait a minute or two. Your site is live at `https://YOUR-USERNAME.github.io/deep-end/`.

## 2. Install it on your Mac

- **Safari** (macOS Sonoma or newer): open your site → **File** → **Add to Dock**.
- **Chrome**: open your site → click the install icon at the right end of the address bar (or ⋮ → **Cast, save and share** → **Install page as app**).

It opens in its own window with its own icon and works offline after the first visit.

## 3. Install it on Android

Open your site in Chrome → ⋮ → **Install app** (or **Add to Home screen**).

### Optional: a real .apk file

1. Go to https://www.pwabuilder.com and paste your site's address.
2. Choose **Package for stores** → **Android** → **Download**.
3. The zip contains an `.apk` you can install on your phone. Android will ask you to allow installs from your browser or file manager the first time.

## 4. Turn on the AI tutor (optional, free)

1. Go to https://aistudio.google.com/apikey and create a Gemini API key.
2. In Deep End, open **Settings**, paste the key and tap **Save and connect**.

Do this once on each device. The key stays in that browser and is only ever sent to Google. On Gemini's free tier, Google limits how many requests you can make per minute and may use what you send to improve its products.

## Moving progress between devices

Progress is saved in each browser separately. To move it: **Logbook** → **Back up or move your progress** → **Download backup file** on one device, then **Restore from a backup file** on the other.

## Updating the site later

Upload the changed files to the same repository (they replace the old ones). The installed app picks up the new version the next time it opens while online.
