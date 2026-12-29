# Adding the demo video

The landing page plays `demo.mp4` from this folder. Nothing in the page has to change.

**Up to 25 MB (upload in the browser)**

1. In this folder choose **Add file**, then **Upload files**, and drop in the video. The name must be exactly `demo.mp4`.
2. Choose **Create a new branch for this commit and start a pull request**, with a message such as `Add demo video to the landing page`.
3. Another group member approves the pull request and it is merged.
4. After a minute or two, open the landing page and check that the video plays.

**Larger than 25 MB**

GitHub does not accept a larger file in the browser. Upload the video to YouTube as unlisted, then edit `docs/index.html` and put the video's ID in `data-youtube=""`. For `https://youtu.be/abc123` the ID is `abc123`. Save it on a new branch in the same way.

The guidelines ask for a video of 3 to 5 minutes.
