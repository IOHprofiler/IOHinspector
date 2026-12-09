# Uploading to the website

Create a personal upload token on the website's account page, then:

```bash
export IOH_TOKEN=ioh_...        # or pass --token
iohinspector upload my_experiment/ --title "My experiment" --tag budget=1000
```

The source is a file, a folder (zipped to `my_experiment.zip` first) or an archive, in any
[supported format](readers.md). What happens:

1. The data is converted and verified locally first, and nothing is sent when verification fails
   (`--no-check` skips this). See [convert and verify](convert-verify.md).
2. The original files are sent in chunks, with progress on stderr; if the upload is interrupted, run the
   same command to continue.
3. The server converts the original again, and the upload is confirmed with the metadata you gave.

| option | meaning |
|---|---|
| `--token`, `--url` | default `$IOH_TOKEN`, and `$IOH_URL` or `https://coaxium.liacs.nl` |
| `--title` | the title of the upload; default the name of the input |
| `--visibility` | `private` (the default), `unlisted` or `public` |
| `--tag KEY[:TYPE]=VALUE` | a tag on the dataset, such as `budget=1000` |
| `--rename OLD=NEW` | rename an algorithm |
| `--compare-by` | the column that defines the groups to compare; default `algorithm_name` |
| `--format`, `--mapping` | the reader, and the column mapping for custom CSV |

From Python, `iohinspector.upload.upload` does the same; see the [reference](../reference/tools.md).
