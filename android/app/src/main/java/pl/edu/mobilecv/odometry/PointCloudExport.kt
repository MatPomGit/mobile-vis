package pl.edu.mobilecv.odometry

/** A point in the first camera frame of a lightweight VO image pair. */
data class TriangulatedPoint(
    val x: Double,
    val y: Double,
    val z: Double,
    val red: Int,
    val green: Int,
    val blue: Int,
    val confidence: Double,
    val timestampMs: Long,
)

internal object PointCloudExport {
    fun encode(points: List<TriangulatedPoint>, usePly: Boolean): String = buildString {
        if (usePly) {
            appendLine("ply")
            appendLine("format ascii 1.0")
            appendLine("comment coordinate_frame=camera_1_triangulated")
            appendLine("comment scale=arbitrary")
            appendLine("element vertex ${points.size}")
            appendLine("property float x")
            appendLine("property float y")
            appendLine("property float z")
            appendLine("property uchar red")
            appendLine("property uchar green")
            appendLine("property uchar blue")
            appendLine("property float confidence")
            // PLY has no standard 64-bit integer type. Double stores epoch milliseconds exactly.
            appendLine("property double timestamp_ms")
            appendLine("end_header")
        } else {
            appendLine("x,y,z,r,g,b,confidence,timestamp_ms")
        }
        val separator = if (usePly) " " else ","
        points.forEach { p ->
            appendLine(
                "${p.x}$separator${p.y}$separator${p.z}$separator" +
                    "${p.red}$separator${p.green}$separator${p.blue}$separator" +
                    "${p.confidence}$separator${p.timestampMs}",
            )
        }
    }
}
