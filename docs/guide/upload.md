# Uploading to the website

`iohinspector upload` sends your data to the new IOHanalyzer website, where the same metrics and
figures are computed. Its address is built in as the default; `--url` (or `$IOH_URL`) sends to
another one. The old IOHanalyzer, the Shiny app at
[iohanalyzer.liacs.nl](https://iohanalyzer.liacs.nl), is a different site; this command does not
send to it.

First create a personal upload token on the website's account page (sign in, then open your
account). Then:

```bash
export IOH_TOKEN=ioh_...        # or pass --token
iohinspector upload my_experiment/ --title "My experiment" --tag budget=1000
```

The source is a file, a folder or an archive, in any [supported format](readers.md). What happens:

1. A folder is zipped first, to `my_experiment.zip` beside it (see [the files it leaves](#the-files-it-leaves)).
2. The data is converted and verified locally, and nothing is sent when verification fails
   (`--no-check` skips this). See [convert and verify](convert-verify.md).
3. The original files are sent in chunks, with progress on stderr; if the upload is interrupted, run
   the same command to continue.
4. The server converts the original again, and the upload is confirmed with the metadata you gave.
   The command prints the id of the new dataset.

| option | meaning |
|---|---|
| `--token` | your upload token; default `$IOH_TOKEN` |
| `--url` | the website to send to; default `$IOH_URL`, else the new IOHanalyzer website |
| `--title` | the title of the upload; default the name of the input |
| `--visibility` | `private` (the default), `unlisted` or `public` |
| `--tag KEY[:TYPE]=VALUE` | a tag on the dataset, such as `budget=1000` |
| `--rename OLD=NEW` | rename an algorithm |
| `--compare-by` | the column that defines the groups to compare; default `algorithm_name` |
| `--format`, `--mapping` | the reader, and the column mapping for custom CSV |
| `--no-check` | skip the local convert and verify |

## The files it leaves

Two files are written beside the source:

- `<folder>.zip`, for a folder: the archive that is sent. It is kept after the upload, and an
  existing one is reused without looking at the folder again. **After you change the folder, delete
  the zip**, or the next upload sends the old data.
- `<archive>.upload.json`, such as `my_experiment.zip.upload.json`: the id and the size of the
  upload in progress. A second run with the same archive (of the same size) continues that upload
  instead of starting a new one, and skips the local check. The file is removed when the upload is
  done. Delete it to start again from the beginning.

## From Python

`iohinspector.upload.upload` does the same and returns the id of the new dataset; the options are
those of the command line, as keyword arguments. This block is not run by the tests, since it sends
data:

```py
import os

from iohinspector.upload import upload

dataset_id = upload(
    "my_experiment",
    token=os.environ["IOH_TOKEN"],
    title="My experiment",
    visibility="unlisted",
    tags=["budget:int=1000"],
    renames={"HC": "HillClimber"},
)
print(dataset_id)
```

It raises `UploadError` when the upload cannot go on, with the reason, and its `code` is the HTTP
status when the server refused: 401 for a wrong or revoked token, 413 for an upload too large for
your quota, 429 for too many uploads in a day. See the [reference](../reference/tools.md#upload).
