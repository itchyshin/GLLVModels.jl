- **Ctrl-C now stops five more post-fit and source-fit calculations (refs #1049).** Five catch blocks in the source-fit,
  Destination-B post-fit and grouped non-Gaussian post-fit code swallowed the interrupt. Other errors are handled as
  before. Many other catch blocks in the package still do this.
