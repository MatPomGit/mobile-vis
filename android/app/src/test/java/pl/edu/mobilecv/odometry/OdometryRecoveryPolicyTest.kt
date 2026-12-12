package pl.edu.mobilecv.odometry

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Testy polityki auto-recovery dla silników odometrii.
 */
class OdometryRecoveryPolicyTest {

    /**
     * Gdy przez kilka klatek brakuje punktów, silnik VO powinien przejść w re-detekcję/degradację.
     */
    @Test
    fun `visual odometry should degrade after repeated low feature frames`() {
        val policy = VisualOdometryEngine.newRecoveryPolicy()

        val first = policy.decide(pointsCount = 0, inlierRatio = 0.0)
        val second = policy.decide(pointsCount = 0, inlierRatio = 0.0)

        assertEquals(TrackingRecoveryAction.NONE, first)
        assertEquals(TrackingRecoveryAction.REDETECT_AND_DEGRADE, second)
    }

    /**
     * Nagły i utrzymany spadek inlier ratio powinien uruchomić lokalny restart trackera.
     */
    @Test
    fun `full odometry should request local tracker restart after inlier drop`() {
        val policy = FullOdometryEngine.newRecoveryPolicy()

        val stable = policy.decide(pointsCount = 60, inlierRatio = 0.7)
        val low1 = policy.decide(pointsCount = 60, inlierRatio = 0.05)
        val low2 = policy.decide(pointsCount = 60, inlierRatio = 0.06)
        val low3 = policy.decide(pointsCount = 60, inlierRatio = 0.08)

        assertEquals(TrackingRecoveryAction.NONE, stable)
        assertEquals(TrackingRecoveryAction.NONE, low1)
        assertEquals(TrackingRecoveryAction.NONE, low2)
        assertEquals(TrackingRecoveryAction.LOCAL_TRACKER_RESTART, low3)
    }

    /**
     * Seria złych ramek nie może powodować nieobsłużonych wyjątków w logice recover.
     */
    @Test
    fun `recovery policy should stay deterministic during long failure streak`() {
        val policy = VisualOdometryEngine.newRecoveryPolicy()
        repeat(20) {
            policy.decide(pointsCount = 0, inlierRatio = 0.0)
        }

        val recovery = policy.decide(pointsCount = 120, inlierRatio = 0.5)
        assertEquals(TrackingRecoveryAction.NONE, recovery)
    }

    @Test
    fun `only lightweight odometry resets the inlier streak after a restart`() {
        val lightweight = VisualOdometryEngine.newRecoveryPolicy()
        val full = FullOdometryEngine.newRecoveryPolicy()
        repeat(3) {
            lightweight.decide(60, 0.05)
            full.decide(60, 0.05)
        }

        assertEquals(TrackingRecoveryAction.NONE, lightweight.decide(60, 0.05))
        assertEquals(TrackingRecoveryAction.LOCAL_TRACKER_RESTART, full.decide(60, 0.05))
    }
}
