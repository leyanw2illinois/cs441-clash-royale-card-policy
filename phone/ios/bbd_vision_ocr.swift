import Foundation
import Vision
import ImageIO

// Persistent local OCR worker. No URLs, device APIs or networking.
while let line = readLine() {
    do {
        let raw = Data(line.utf8)
        let encoded = try JSONSerialization.jsonObject(with: raw) as! [String]
        var output = [[[String: Any]]]()
        for entry in encoded {
            guard let bytes = Data(base64Encoded: entry),
                  let source = CGImageSourceCreateWithData(bytes as CFData, nil),
                  let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                output.append([])
                continue
            }
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = false
            request.recognitionLanguages = ["en-US"]
            let handler = VNImageRequestHandler(cgImage: image, options: [:])
            try handler.perform([request])
            let rows = (request.results ?? []).compactMap { observation -> [String: Any]? in
                guard let candidate = observation.topCandidates(1).first else { return nil }
                return ["text": candidate.string, "confidence": candidate.confidence]
            }
            output.append(rows)
        }
        let data = try JSONSerialization.data(withJSONObject: output, options: [.sortedKeys])
        print(String(data: data, encoding: .utf8)!)
        fflush(stdout)
    } catch {
        print("[]")
        fflush(stdout)
    }
}
