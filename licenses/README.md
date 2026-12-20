# License scope

The [project license](../LICENSE) applies to ShaderVerifier’s own code and documentation. It uses the [MITNC-1.0 template](https://github.com/the-shop/mitnc/blob/c60939f0d38bcd3368c16680de33d2cf96adb87a/LICENSE) with the project copyright notice.

Third-party dependencies keep their own licenses. This directory includes the [Apache License 2.0](Apache-2.0.txt) for dependencies that use it. The local Windows packaging script collects dependency licenses and notices in `THIRD_PARTY_NOTICES.txt` and Rust standard library notices in `licenses/COPYRIGHT-library.html`.

Engine files, generated headers and local shader dumps that users supply remain subject to their own terms. Keep them outside the repository.

## 许可范围

ShaderVerifier 自身的代码和文档采用 [MITNC-1.0](../LICENSE)。第三方依赖沿用各自的许可。本目录中的 Apache 2.0 文本供相关依赖使用。本机打包时，脚本会收集依赖和 Rust 标准库的许可声明。

引擎文件、生成头和着色器转储请保存在仓库外，按各自的许可使用。
