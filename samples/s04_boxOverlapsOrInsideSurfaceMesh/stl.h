/*
MIT License

Copyright (c) 2024 Innoptech

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

出于“流优先设计”考虑，接口设计上 serialize 和 deserialize 相关函数都接收 Stream&，而不是直接接收文件路径。
这么做的主要考虑原因一般有这几个：
1.更通用, 当前 stl.h:130 的接口接收 Stream&，可以写到文件、内存（stringstream）、网络缓冲等，不被文件路径绑定。
2.职责分离, 序列化只负责“写格式”，文件打开方式（覆盖/追加、权限、路径编码、异常策略）由调用方控制。
3.与读取接口风格一致, 现有读取核心也是基于流（如 deserializeStl(stream)），保持 API 一致。

补充：处理 Binary STL 时必须使用 `std::ios::binary` 打开文件，否则在部分平台（尤其 Windows）可能发生换行转换或偏移错误，导致读写结果不可靠。
ASCII STL 受影响较小，但为保证跨平台一致性，建议统一使用二进制模式打开文件。

### 关于 MAX_TRIANGLES 宏说明
1.deserializeAsciiStl 有自己的 max_triangles 参数，默认是 unlimited（size_t 最大值），它不直接使用 MAX_TRIANGLES。
2.当前库的统一安全策略主要是：
-Binary 读取默认受 MAX_TRIANGLES 保护（且可通过 activateOverflowSafety 关闭）
-ASCII 读取默认不受 MAX_TRIANGLES 限制，除非调用方传 max_triangles
-追加流程里为了防止合并溢出，两个分支都用了 MAX_TRIANGLES
 */

#pragma once
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <iterator>
#include <unordered_map>
#include <tuple>
#include <cmath>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <type_traits>
#include <vector>

#define MAX_TRIANGLES 1000000

namespace openstl
{
    /**
     * @brief ASCII STL 输出精度配置。
     *
     * -1: 保持流默认行为（与历史版本一致）。
     * >=0: 使用 std::setprecision(value)。
     */
    inline int& asciiOutputPrecision() {
        static int precision = -1;
        return precision;
    }

    /**
     * @brief 设置 ASCII STL 输出精度。
     * @param precision -1 表示恢复默认行为；>=0 表示有效数字位数。
     */
    inline void setAsciiOutputPrecision(int precision) {
        if (precision < -1) {
            throw std::invalid_argument("ASCII output precision must be -1 or >= 0.");
        }
        asciiOutputPrecision() = precision;
    }

// Disable padding for the structure
#pragma pack(push, 1)
    struct Vec3 {
        float x, y, z;
    };

    struct Triangle {
        Vec3 normal, v0, v1, v2;
        uint16_t attribute_byte_count;
    };
#pragma pack(pop)

    //---------------------------------------------------------------------------------------------------------
    // Serialize
    //---------------------------------------------------------------------------------------------------------
    enum class StlFormat { ASCII, Binary };

    /**
     * @brief Serialize a vector of triangles to an ASCII STL format and write it to the provided stream.
     *
     * This function writes the vector of triangles to the stream in ASCII STL format, where each triangle
     * is represented by its normal vector and three vertices.
     *
     * @tparam Stream The type of the output stream.
     * @param triangles The vector of triangles to serialize.
     * @param stream The output stream to write the serialized data to.
     */
    template<typename Stream, typename Container>
    void serializeAsciiStl(const Container& triangles, Stream& stream) {
        const auto old_precision = stream.precision();
        if (asciiOutputPrecision() >= 0) {
            stream << std::setprecision(asciiOutputPrecision());
        }

        stream << "solid\n";
        for (const auto& tri : triangles) {
            stream << "facet normal " << tri.normal.x << " " << tri.normal.y << " " << tri.normal.z << std::endl;
            stream << "outer loop" << std::endl;
            stream << "vertex " << tri.v0.x << " " << tri.v0.y << " " << tri.v0.z << std::endl;
            stream << "vertex " << tri.v1.x << " " << tri.v1.y << " " << tri.v1.z << std::endl;
            stream << "vertex " << tri.v2.x << " " << tri.v2.y << " " << tri.v2.z << std::endl;
            stream << "endloop" << std::endl;
            stream << "endfacet" << std::endl;
        }
        stream << "endsolid\n";

        if (asciiOutputPrecision() >= 0) {
            stream.precision(old_precision);
        }
    }

    /**
     * @brief Serialize a vector of triangles in binary STL format and write to a stream.
     *
     * @tparam Stream The type of the output stream.
     * @param triangles The vector of triangles to serialize.
     * @param stream The output stream to write the serialized data.
     */
    template<typename Stream, typename Container>
    void serializeBinaryStl(const Container& triangles, Stream& stream) {
        // Write header (80 bytes for comments)
        char header[80] = "STL Exported by OpenSTL [https://github.com/Innoptech/OpenSTL]";
        stream.write(header, sizeof(header));

        // Write triangle count (4 bytes)
        auto triangleCount = static_cast<uint32_t>(triangles.size());
        stream.write(reinterpret_cast<const char*>(&triangleCount), sizeof(triangleCount));

        // Write triangles
        for (const auto& tri : triangles) {
            stream.write(reinterpret_cast<const char*>(&tri), sizeof(Triangle));
        }
    }


    /**
     * @brief Serialize a vector of triangles in the specified STL format and write to a stream.
     *
     * @tparam Stream The type of the output stream.
     * @param triangles The vector of triangles to serialize.
     * @param stream The output stream to write the serialized data.
     * @param format The format of the STL file (ASCII or binary).
     */
    template <typename Stream, typename Container,
              typename = std::enable_if_t<std::is_base_of_v<std::ostream, std::remove_reference_t<Stream>>>>
    inline void serialize(const Container& triangles, Stream& stream, StlFormat format) {
        switch (format) {
            case StlFormat::ASCII:
                serializeAsciiStl(triangles, stream);
                break;
            case StlFormat::Binary:
                serializeBinaryStl(triangles, stream);
                break;
        }
    }

    template <typename Container>
    inline void serialize(const Container& triangles, const std::string& file_name, StlFormat format=StlFormat::Binary) {
        std::ofstream stream(file_name, std::ios::binary);
        if (!stream.is_open()) {
            throw std::runtime_error("Failed to open file: " + file_name);
        }
        serialize(triangles, stream, format);
        if (stream.fail()) {
            throw std::runtime_error("Failed to write STL file: " + file_name);
        }
    }

    //---------------------------------------------------------------------------------------------------------
    // Deserialize
    //---------------------------------------------------------------------------------------------------------

    /**
     * A library-level configuration to activate/deactivate the buffer overflow safety
     * @return
     */
    inline bool& activateOverflowSafety() {
        static bool safety_enabled = true;
        return safety_enabled;
    }

    /**
     * @brief Trim leading whitespace from a string_view.
     *
     * @param sv Input string view.
     * @return A string_view with leading whitespace removed.
     */
    inline std::string_view ltrim(std::string_view sv) noexcept {
        size_t i{0};
        while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
        return sv.substr(i);
    }

    /**
     * @brief Case-insensitive prefix match.
     *
     * @param hay Line to inspect.
     * @param needle Expected prefix.
     * @return True if hay starts with needle (ignoring case).
     */
    inline bool istarts_with(std::string_view hay, std::string_view needle) noexcept {
        if (hay.size() < needle.size()) return false;
        for (size_t i = 0; i < needle.size(); ++i) {
            const auto a = std::tolower(static_cast<unsigned char>(hay[i]));
            const auto b = std::tolower(static_cast<unsigned char>(needle[i]));
            if (a != b) return false;
        }
        return true;
    }

    /**
     * @brief Read a line or throw if the stream ends unexpectedly.
     *
     * @tparam Stream Input stream type.
     * @param s Stream to read from.
     * @param context Context string for error reporting.
     * @return The read line (without newline).
     *
     * @throws std::runtime_error If EOF is reached unexpectedly.
     */
    template <typename Stream>
    inline std::string getline_or_throw(Stream& s, const char* context) {
        std::string out{};
        if (!std::getline(s, out)) {
            throw std::runtime_error(std::string("Unexpected end of stream while reading ") + context);
        }
        return out;
    }

    /**
     * @brief Parse three floats from a line after a given ASCII STL keyword.
     *
     * Accepts scientific notation; uses C locale for numeric parsing.
     *
     * @param line Input line (whitespace tolerated).
     * @param keyword Expected leading keyword ("facet normal" or "vertex").
     * @param a Output float #1.
     * @param b Output float #2.
     * @param c Output float #3.
     *
     * @throws std::runtime_error On keyword mismatch or parsing failure.
     */
    inline void parse_three_floats_after(std::string_view line,
                                         std::string_view keyword,
                                         float& a, float& b, float& c)
    {
        line = ltrim(line);
        if (!istarts_with(line, keyword)) {
            throw std::runtime_error("Expected keyword '" + std::string(keyword) + "' not found.");
        }
        std::string_view rest = ltrim(line.substr(keyword.size()));

        // Use classic C locale to ensure '.' and scientific notation work regardless of global locale.
        std::istringstream iss{std::string(rest)};
        iss.imbue(std::locale::classic());
        if (!(iss >> a >> b >> c)) {
            throw std::runtime_error("Failed to parse three floats after '" + std::string(keyword) + "'.");
        }
    }

    /**
     * @brief Read one vertex from an ASCII STL vertex line.
     *
     * Expected syntax: "vertex x y z"
     *
     * @tparam Stream Input stream type.
     * @param stream Stream positioned at a vertex line.
     * @param v Output vertex coordinates.
     *
     * @throws std::runtime_error On malformed or missing vertex line.
     */
    template <typename Stream>
    inline void readVertex(Stream& stream, Vec3& v) {
        const std::string line = getline_or_throw(stream, "vertex line");
        parse_three_floats_after(std::string_view(line), "vertex", v.x, v.y, v.z);
    }

    /**
     * @brief Deserialize triangles from an ASCII STL input stream.
     *
     * Supports scientific notation and variable whitespace.
     * Ignores unrelated lines (endfacet/endsolid/comments).
     *
     * @tparam Stream Input stream type.
     * @param stream Stream containing ASCII STL data.
     * @param max_triangles Optional safety bound (default: unlimited).
     *
     * @return Vector of parsed triangles.
     *
     * @throws std::runtime_error On malformed geometry or size overflow.
     */
    template <typename Stream>
    inline std::vector<Triangle> deserializeAsciiStl(
            Stream& stream,
            std::size_t max_triangles = std::numeric_limits<std::size_t>::max())
    {
        std::vector<Triangle> tris;
        std::string raw;

        while (std::getline(stream, raw)) {
            std::string_view line = ltrim(std::string_view(raw));

            if (!istarts_with(line, "facet normal")) {
                // Tolerate other lines (solid/endsolid/endfacet/endloop/comments).
                continue;
            }

            Triangle t{};
            parse_three_floats_after(line, "facet normal", t.normal.x, t.normal.y, t.normal.z);

            // Read and optionally validate the 'outer loop' line.
            const std::string outer = getline_or_throw(stream, "'outer loop'");
            // If you want strictness, uncomment:
            // if (!istarts_with(ltrim(std::string_view(outer)), "outer loop")) {
            //     throw std::runtime_error("Expected 'outer loop' after 'facet normal'.");
            // }

            // Three vertices
            readVertex(stream, t.v0);
            readVertex(stream, t.v1);
            readVertex(stream, t.v2);

            tris.push_back(t);
            if (tris.size() > max_triangles) {
                throw std::runtime_error("Triangle count exceeds the maximum allowable value.");
            }
        }

        return tris;
    }

    /**
     * @brief Deserialize a binary STL file from a stream and convert it to a vector of triangles.
     *
     * @tparam Stream The type of the input stream.
     * @param stream The input stream from which to read the binary STL data.
     * @return A vector of triangles representing the geometry from the binary STL file.
     */
    template <typename Stream>
    std::vector<Triangle> deserializeBinaryStl(Stream& stream) {
        auto start_pos = stream.tellg();
        stream.seekg(0, std::ios::end);
        auto end_pos = stream.tellg();
        stream.seekg(start_pos);

        if (end_pos - start_pos < 84) {
            throw std::runtime_error("File is too small to be a valid STL file.");
        }

        char header[80];
        stream.read(header, sizeof(header));

        if (stream.gcount() != sizeof(header)) {
            throw std::runtime_error("Failed to read the full header. Possible corruption or incomplete file.");
        }

        uint32_t triangle_qty;
        stream.read(reinterpret_cast<char*>(&triangle_qty), sizeof(triangle_qty));

        if (stream.gcount() != sizeof(triangle_qty) || stream.fail() || stream.eof()) {
            throw std::runtime_error("Failed to read the triangle count. Possible corruption or incomplete file.");
        }

        // Apply the triangle count limit only if activateOverflowSafety is true
        if (activateOverflowSafety() && triangle_qty > MAX_TRIANGLES) {
            throw std::runtime_error("Triangle count exceeds the maximum allowable value.");
        }

        std::size_t expected_data_size = sizeof(Triangle) * triangle_qty;

        if (end_pos - stream.tellg() < static_cast<std::streamoff>(expected_data_size)) {
            throw std::runtime_error("Not enough data in stream for the expected triangle count.");
        }

        std::vector<Triangle> triangles(triangle_qty);
        stream.read(reinterpret_cast<char*>(triangles.data()), expected_data_size);

        if (stream.gcount() != expected_data_size || stream.fail() || stream.eof()) {
            throw std::runtime_error("Failed to read the expected number of triangles. Possible corruption or incomplete file.");
        }

        return triangles;
    }

    /**
     * @brief 检查输入流是否为 ASCII STL。
     *
     * 修改前：
     * - 仅检查第 1 行包含 "solid" 且第 2 行包含 "facet normal"。
     * - 空 ASCII STL（如仅有 solid/endsolid）会被误判为非 ASCII。
     *
     * 修改后：
     * - 首行（忽略前导空白、大小写）必须以 "solid" 开头。
     * - 后续非空行中只要出现 "facet normal" 或 "endsolid" 即判定为 ASCII。
     * - 可正确识别空 ASCII STL，并在结束前恢复流状态与读指针。
     *
     * @tparam Stream 输入流类型。
     * @param stream 需要检测的输入流。
     * @return 若为 ASCII STL 返回 true，否则返回 false。
     */
    template <typename Stream>
    inline bool isAscii(Stream& stream)
    {
        std::string line;
        if (!std::getline(stream, line)) {
            stream.clear();
            stream.seekg(0);
            return false;
        }

        std::string_view first = ltrim(std::string_view(line));
        if (!istarts_with(first, "solid")) {
            stream.clear();
            stream.seekg(0);
            return false;
        }

        bool ascii_marker_found = false;
        while (std::getline(stream, line)) {
            std::string_view current = ltrim(std::string_view(line));
            if (current.empty()) {
                continue;
            }

            // Accept both non-empty ASCII STL (facet normal) and empty ASCII STL (endsolid).
            if (istarts_with(current, "facet normal") || istarts_with(current, "endsolid")) {
                ascii_marker_found = true;
                break;
            }
        }

        stream.clear();
        stream.seekg(0);
        return ascii_marker_found;
    }

    /**
     * @brief Deserialize an STL file from a stream and convert it to a vector of triangles.
     *
     * This function detects the format of the STL file (ASCII or binary) by examining the content
     * of the input stream and calls the appropriate deserialization function accordingly.
     *
     * @tparam Stream The type of the input stream.
     * @param stream The input stream from which to read the STL data.
     * @return A vector of triangles representing the geometry from the STL file.
     */
    template <typename Stream>
    inline std::vector<Triangle> deserializeStl(Stream& stream)
    {
        if (isAscii(stream)) {
            return deserializeAsciiStl(stream);
        }
        return deserializeBinaryStl(stream);
    }

    /**
     * @brief 向目标 STL 文件追加三角形数据。
     *
     * 对于二进制目标 STL：更新头部三角形数量，并在文件尾追加三角形记录。
     * 对于 ASCII 目标 STL：为保证正确性，回退到“反序列化 + 重写”流程。
     *
     * @param destination_file 将被原地更新的目标 STL 文件。
     * @param source_triangles 需要追加的三角形集合。
     * @return 追加完成后 destination_file 中的三角形总数。
     *
     * @throws std::runtime_error 当文件读写失败或 STL 内容格式异常时抛出。
     */
    inline std::size_t appendStlFile(const std::string& destination_file,
                                     const std::vector<Triangle>& source_triangles)
    {
        std::fstream destination_io(destination_file, std::ios::binary | std::ios::in | std::ios::out);
        if (!destination_io.is_open()) {
            throw std::runtime_error("Failed to open destination STL file: " + destination_file);
        }

        if (!isAscii(destination_io)) {
            char header[80]{};
            destination_io.read(header, sizeof(header));
            if (destination_io.gcount() != sizeof(header)) {
                throw std::runtime_error("Failed to read destination STL header: " + destination_file);
            }

            uint32_t destination_count_u32{0};
            destination_io.read(reinterpret_cast<char*>(&destination_count_u32), sizeof(destination_count_u32));
            if (destination_io.gcount() != sizeof(destination_count_u32) || destination_io.fail()) {
                throw std::runtime_error("Failed to read destination triangle count: " + destination_file);
            }

            const std::size_t destination_count = static_cast<std::size_t>(destination_count_u32);
            const std::size_t merged_count = destination_count + source_triangles.size();

            if (activateOverflowSafety() && merged_count > MAX_TRIANGLES) {
                throw std::runtime_error("Merged triangle count exceeds MAX_TRIANGLES.");
            }
            if (merged_count > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
                throw std::runtime_error("Merged triangle count exceeds binary STL header capacity.");
            }

            destination_io.clear();
            destination_io.seekp(0, std::ios::end);
            if (destination_io.fail()) {
                throw std::runtime_error("Failed to seek to destination STL end: " + destination_file);
            }

            for (const auto& tri : source_triangles) {
                destination_io.write(reinterpret_cast<const char*>(&tri), sizeof(Triangle));
            }
            if (destination_io.fail()) {
                throw std::runtime_error("Failed while appending triangles to destination STL: " + destination_file);
            }

            const uint32_t merged_count_u32 = static_cast<uint32_t>(merged_count);
            destination_io.seekp(80, std::ios::beg);
            destination_io.write(reinterpret_cast<const char*>(&merged_count_u32), sizeof(merged_count_u32));
            if (destination_io.fail()) {
                throw std::runtime_error("Failed to update destination triangle count header: " + destination_file);
            }

            return merged_count;
        }

        destination_io.close();

        std::ifstream destination_input(destination_file, std::ios::binary);
        if (!destination_input.is_open()) {
            throw std::runtime_error("Failed to open destination STL file: " + destination_file);
        }
        std::vector<Triangle> destination_triangles = deserializeStl(destination_input);
        destination_input.close();

        if (activateOverflowSafety()) {
            const std::size_t merged_count = destination_triangles.size() + source_triangles.size();
            if (merged_count > MAX_TRIANGLES) {
                throw std::runtime_error("Merged triangle count exceeds MAX_TRIANGLES.");
            }
        }

        destination_triangles.insert(destination_triangles.end(), source_triangles.begin(), source_triangles.end());

        std::ofstream destination_output(destination_file, std::ios::binary | std::ios::trunc);
        if (!destination_output.is_open()) {
            throw std::runtime_error("Failed to open destination STL file for writing: " + destination_file);
        }

        serialize(
            destination_triangles,
            destination_output,
            StlFormat::ASCII
        );

        if (destination_output.fail()) {
            throw std::runtime_error("Failed while writing merged STL file: " + destination_file);
        }

        return destination_triangles.size();
    }

    /**
     * @brief 将源 STL 文件中的三角形追加到目标 STL 文件。
     *
     * 目标文件会保持原有格式（ASCII 或 Binary）。
     *
     * @param destination_file 将被原地更新的目标 STL 文件。
     * @param source_file 提供待追加三角形的源 STL 文件。
     * @return 追加完成后 destination_file 中的三角形总数。
     *
     * @throws std::runtime_error 当文件读写失败或 STL 内容格式异常时抛出。
     */
    inline std::size_t appendStlFile(const std::string& destination_file,
                                     const std::string& source_file)
    {
        if (destination_file == source_file) {
            throw std::runtime_error("destination_file and source_file must be different files.");
        }

        std::ifstream source_input(source_file, std::ios::binary);
        if (!source_input.is_open()) {
            throw std::runtime_error("Failed to open source STL file: " + source_file);
        }
        const std::vector<Triangle> source_triangles = deserializeStl(source_input);
        source_input.close();

        return appendStlFile(destination_file, source_triangles);
    }

    //---------------------------------------------------------------------------------------------------------
    // Conversion Utils
    //---------------------------------------------------------------------------------------------------------
    using Face = std::array<size_t, 3>; // v0, v1, v2

    inline bool operator==(const Vec3& rhs, const Vec3& lhs) {
        return std::tie(rhs.x, rhs.y, rhs.z) == std::tie(lhs.x, lhs.y, lhs.z);
    }

    struct Vec3Hash {
        std::size_t operator()(const Vec3& vertex) const {
            // Combine hashes of x, y, and z using bitwise XOR
            return std::hash<float>{}(vertex.x) ^ std::hash<float>{}(vertex.y) ^ std::hash<float>{}(vertex.z);
        }
    };

    /**
     * @brief  Find the inverse map: vertex -> face idx
     * @param triangles The container of triangles from which to find unique vertices
     * @return A hash map that maps: for each unique vertex -> a vector of corresponding face indices
     */
    template<typename Container>
    inline std::unordered_map<Vec3, std::vector<size_t>, Vec3Hash> findInverseMap(const Container& triangles)
    {
        std::unordered_map<Vec3, std::vector<size_t>, Vec3Hash> map{};
        size_t triangleIdx{0};
        for (const auto& tri : triangles) {
            for(const auto vertex : {&tri.v0, &tri.v1, &tri.v2})
            {
                auto it = map.find(*vertex);
                if (it != std::end(map)) {
                    it->second.emplace_back(triangleIdx);
                    continue;
                }
                map[*vertex] = {triangleIdx};
            }
            ++triangleIdx;
        }
        return map;
    }


    /**
     * @brief Finds unique vertices from a vector of triangles
     * @param triangles The container of triangles to convert
     * @return An tuple containing respectively the vector of vertices and the vector of face indices
     */
    template<typename Container>
    inline std::tuple<std::vector<Vec3>, std::vector<Face>>
    convertToVerticesAndFaces(const Container& triangles) {
        const auto& inverseMap = findInverseMap(triangles);
        auto verticesNum = inverseMap.size();
        std::vector<Vec3> vertices{}; vertices.reserve(verticesNum);
        std::vector<Face> faces(triangles.size());
        std::vector<uint8_t> vertexPositionInFace(triangles.size(), 0u);
        size_t vertexIdx{0};
        for(const auto& item : inverseMap) {
            vertices.emplace_back(item.first);
            // Multiple faces can have the same vertex index
            for(const auto faceIdx : item.second)
                faces[faceIdx][vertexPositionInFace[faceIdx]++] = vertexIdx;
            ++vertexIdx;
        }
        return std::make_tuple(std::move(vertices), std::move(faces));
    }

    inline Vec3 operator-(const Vec3& rhs, const Vec3& lhs) {
        return {rhs.x - lhs.x, rhs.y - lhs.y, rhs.z - lhs.z};
    }

    inline Vec3 crossProduct(const Vec3& a, const Vec3& b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }

    /**
     * @brief Convert vertices and faces to triangles.
     * @param vertices The container of vertices.
     * @param faces The container of faces.
     * @return A vector of triangles constructed from the vertices and faces.
     */
    template<typename ContainerA, typename ContainerB>
    inline std::vector<Triangle> convertToTriangles(const ContainerA& vertices, const ContainerB& faces)
    {
        if (faces.size() == 0)
            return {};

        std::vector<Triangle> triangles; triangles.reserve(faces.size());
        auto getVertex = [&vertices](std::size_t index) {
            return std::next(std::begin(vertices), index);
        };
        auto minmax = std::max_element(&std::begin(faces)->at(0), &std::begin(faces)->at(0)+faces.size()*3);

        // Check if the minimum and maximum indices are within the bounds of the vector
        if (*minmax >= static_cast<int>(vertices.size())) {
            throw std::out_of_range("Face index out of range");
        }

        for (const auto& face : faces) {
            auto v0 = getVertex(face[0]);
            auto v1 = getVertex(face[1]);
            auto v2 = getVertex(face[2]);
            const auto normal = crossProduct(*v1 - *v0, *v2 - *v0);
            triangles.emplace_back(Triangle{normal, *v0, *v1, *v2, 0u});
        }
        return triangles;
    }

    //---------------------------------------------------------------------------------------------------------
    // Topology Utils
    //---------------------------------------------------------------------------------------------------------
    /**
     * DisjointSet class to manage disjoint sets with union-find.
     */
    class DisjointSet {
        std::vector<size_t> parent;
        std::vector<size_t> rank;

    public:
        explicit DisjointSet(size_t size) : parent(size), rank(size, 0) {
            for (size_t i = 0; i < size; ++i) parent[i] = i;
        }

        size_t find(size_t x) {
            if (parent[x] != x) parent[x] = find(parent[x]);
            return parent[x];
        }

        void unite(size_t x, size_t y) {
            size_t rootX = find(x), rootY = find(y);
            if (rootX != rootY) {
                if (rank[rootX] < rank[rootY]) parent[rootX] = rootY;
                else if (rank[rootX] > rank[rootY]) parent[rootY] = rootX;
                else {
                    parent[rootY] = rootX;
                    ++rank[rootX];
                }
            }
        }

        bool connected(size_t x, size_t y) {
            return find(x) == find(y);
        }
    };

    /**
     * Identifies and groups connected components of faces based on shared vertices.
     *
     * @param vertices A container of vertices.
     * @param faces A container of faces, where each face is a collection of vertex indices.
     * @return A vector of connected components, where each component is a vector of faces.
     */
    template<typename ContainerA, typename ContainerB>
    inline std::vector<std::vector<Face>>
    findConnectedComponents(const ContainerA& vertices, const ContainerB& faces) {
        DisjointSet ds{vertices.size()};
        for (const auto& tri : faces) {
            ds.unite(tri[0], tri[1]);
            ds.unite(tri[0], tri[2]);
        }

        std::vector<std::vector<Face>> result;
        std::unordered_map<size_t, size_t> rootToIndex;

        for (const auto& tri : faces) {
            size_t root = ds.find(tri[0]);
            if (rootToIndex.find(root) == rootToIndex.end()) {
                rootToIndex[root] = result.size();
                result.emplace_back();
            }
            result[rootToIndex[root]].push_back(tri);
        }
        return result;
    }

} //namespace openstl
