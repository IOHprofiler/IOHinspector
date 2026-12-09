# Command line

`iohinspector` has three commands. The options are described in [convert and verify](../guide/convert-verify.md)
and [uploading](../guide/upload.md).

```text
iohinspector convert SOURCE DATASET [--format F] [--mapping FILE] [--dataset-id ID]
                     [--tag KEY[:TYPE]=VALUE ...] [--tags-from-path PATTERN] [--overwrite]
iohinspector verify  SOURCE DATASET [--report FILE]
iohinspector upload  SOURCE [--token TOKEN] [--url URL] [--title TITLE]
                     [--visibility {private,unlisted,public}] [--tag KEY[:TYPE]=VALUE]
                     [--rename OLD=NEW] [--compare-by COLUMN] [--format F] [--mapping FILE]
                     [--no-check]
```

`iohinspector COMMAND --help` prints the options of a command.
