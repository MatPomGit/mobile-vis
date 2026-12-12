package pl.edu.mobilecv.odometry

internal enum class TrackingRecoveryAction {
    NONE,
    REDETECT_AND_DEGRADE,
    LOCAL_TRACKER_RESTART,
}

/** The frame-count policy shared by both engines, independent of OpenCV. */
internal class TrackingRecoveryPolicy(
    private val minPoints: Int,
    private val minInlierRatio: Double,
    private val resetInlierStreakAfterRestart: Boolean,
) {
    private var lowPointStreak = 0
    private var lowInlierStreak = 0

    fun resetPointStreak() {
        lowPointStreak = 0
    }

    fun decide(pointsCount: Int, inlierRatio: Double): TrackingRecoveryAction {
        lowPointStreak = if (pointsCount < minPoints) lowPointStreak + 1 else 0
        lowInlierStreak = if (inlierRatio < minInlierRatio) lowInlierStreak + 1 else 0
        return when {
            lowPointStreak >= LOW_POINT_FRAMES -> TrackingRecoveryAction.REDETECT_AND_DEGRADE
            lowInlierStreak >= LOW_INLIER_FRAMES -> {
                if (resetInlierStreakAfterRestart) lowInlierStreak = 0
                TrackingRecoveryAction.LOCAL_TRACKER_RESTART
            }
            else -> TrackingRecoveryAction.NONE
        }
    }

    private companion object {
        const val LOW_POINT_FRAMES = 2
        const val LOW_INLIER_FRAMES = 3
    }
}
