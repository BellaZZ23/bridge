# Privacy

This app keeps a small anonymous usage log so that its use can be reported in
research outputs and so that problems can be found.

## What is recorded

For each event (opening the app, opening a page, running the generator, the FE
solver, the pipeline or ROI detection, uploading a scan, opening the WebGL
viewer):

- the time (UTC)
- a random id created when the app is opened, which lasts for that visit only
- the page and the event name
- a few numbers about the action, such as the volume dimensions, the upload
  size in megabytes and the file format

## What is not recorded

- names, e-mail addresses or IP addresses
- cookies or anything that links one visit to another
- file names
- images, masks, strain fields or any other uploaded data

Uploaded scans are held in memory for the visit. The app does not keep them
on disk; the only exception is a temporary file used while a NIfTI scan is
being read, which is deleted straight afterwards.

## Feedback form

Every page has a "Send feedback" form in the sidebar. If you use it, what you
type (a rating, what you were trying to do, and your comment) is stored with
the page name, the app version and the time. An e-mail address is stored
only if you tick "You may contact me about this"; otherwise it is discarded.
Whoever runs the app can switch the form off with `TRABECULAR_FEEDBACK=off`.

## Where it is kept

In a SQLite file on the machine that runs the app (`data/usage/usage.db`).
It is not sent to any third party.

## Switching it off

Whoever runs the app can turn the log off by setting the environment variable
`TRABECULAR_TRACKING=off`.

## Contact

Isabella Florez, University of Greenwich.
