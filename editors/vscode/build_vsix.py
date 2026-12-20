#!/usr/bin/env python3
"""Zero-dependency VSIX packager for `editors/vscode` (no npm / vsce required)."""

import json
import pathlib
import sys
import zipfile
from xml.sax.saxutils import escape

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def build_vsix(out_path: pathlib.Path) -> None:
    pkg = json.loads((HERE / "package.json").read_text(encoding="utf-8"))
    version = pkg["version"]
    publisher = pkg["publisher"]
    ext_id = pkg["name"]
    display_name = pkg["displayName"]
    desc = escape(pkg["description"])
    icon = pkg["icon"]
    engine = pkg["engines"]["vscode"]

    content_types = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".png" ContentType="image/png"/>
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".md" ContentType="text/markdown"/>
  <Default Extension=".txt" ContentType="text/plain"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
</Types>
"""

    manifest = f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{ext_id}" Version="{version}" Publisher="{publisher}" />
    <DisplayName>{display_name}</DisplayName>
    <Description xml:space="preserve">{desc}</Description>
    <Tags>apsis,systems,verification,smt,aerospace,quantum</Tags>
    <Categories>Programming Languages</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{engine}" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Source" Value="https://github.com/apsislang/apsis.git" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Getstarted" Value="https://apsislang.org" />
      <Property Id="Microsoft.VisualStudio.Services.Links.GitHub" Value="https://github.com/apsislang/apsis.git" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Support" Value="https://github.com/apsislang/apsis/issues" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Learn" Value="https://apsislang.org/docs/" />
    </Properties>
    <Icon>extension/{icon}</Icon>
    <License>extension/LICENSE.txt</License>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Services.Icons.Default" Path="extension/{icon}" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Changelog" Path="extension/CHANGELOG.md" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.License" Path="extension/LICENSE.txt" Addressable="true" />
  </Assets>
</PackageManifest>
"""

    files = ["package.json", "README.md", "CHANGELOG.md", *pkg["files"]]
    if icon not in files:
        raise ValueError("Extension icon must be included in package.json files")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("extension.vsixmanifest", manifest)
        zf.writestr("extension/LICENSE.txt", (ROOT / "LICENSE").read_text(encoding="utf-8"))
        for rel in files:
            zf.write(HERE / rel, f"extension/{rel}")


if __name__ == "__main__":
    pkg = json.loads((HERE / "package.json").read_text(encoding="utf-8"))
    default_out = HERE / f"apsis-lang-{pkg['version']}.vsix"
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default_out
    build_vsix(target)
    print(f"Built {target} ({target.stat().st_size} bytes)")
