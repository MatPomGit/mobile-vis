package pl.edu.mobilecv.odometry

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PointCloudExportTest {
    private val point = TriangulatedPoint(0.25, -0.5, 2.0, 10, 20, 30, 0.875, 1780000000123L)

    @Test
    fun csvKeepsXyzRgbPrefixAndIncludesConfidenceAndTimestamp() {
        val lines = PointCloudExport.encode(listOf(point), usePly = false).trimEnd().lines()

        assertEquals(
            listOf(
                "x,y,z,r,g,b,confidence,timestamp_ms",
                "0.25,-0.5,2.0,10,20,30,0.875,1780000000123",
            ),
            lines,
        )
    }

    @Test
    fun plyUsesStandardPropertyTypesAndMatchingVertexRows() {
        val second = point.copy(x = 0.75, timestampMs = 1780000000124L)
        val lines = PointCloudExport.encode(listOf(point, second), usePly = true).trimEnd().lines()
        val endHeader = lines.indexOf("end_header")

        assertEquals(listOf("ply", "format ascii 1.0"), lines.take(2))
        assertTrue("comment coordinate_frame=camera_1_triangulated" in lines)
        assertTrue("element vertex 2" in lines)
        assertEquals(
            listOf("x", "y", "z", "red", "green", "blue", "confidence", "timestamp_ms"),
            lines.take(endHeader).filter { it.startsWith("property ") }.map { it.substringAfterLast(' ') },
        )
        assertTrue("property double timestamp_ms" in lines)
        assertEquals(
            listOf("0.25 -0.5 2.0 10 20 30 0.875 1780000000123", "0.75 -0.5 2.0 10 20 30 0.875 1780000000124"),
            lines.drop(endHeader + 1),
        )
    }
}
