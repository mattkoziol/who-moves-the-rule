// Recognize text in image files with macOS Vision. Usage: ocr <image> [<image> ...]; prints text per file, separated by \f.
import Foundation
import Vision

for path in CommandLine.arguments.dropFirst() {
    guard let url = Optional(URL(fileURLWithPath: path)),
          let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { print("\u{0C}"); continue }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = true
    try? VNImageRequestHandler(cgImage: img).perform([req])
    let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    print(lines.joined(separator: "\n"))
    print("\u{0C}")
}
