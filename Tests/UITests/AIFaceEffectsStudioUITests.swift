import XCTest

final class AIFaceEffectsStudioUITests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    func testMainTabNavigationAcrossFourStudioTabs() throws {
        let app = XCUIApplication()
        app.launch()

        let tabBar = app.tabBars.firstMatch
        XCTAssertTrue(tabBar.waitForExistence(timeout: 5.0))

        tabBar.buttons["Photo & Video"].tap()
        XCTAssertTrue(app.navigationBars["Photo & Video Lab"].waitForExistence(timeout: 3.0))

        tabBar.buttons["Avatar Studio"].tap()
        XCTAssertTrue(app.navigationBars["Avatar Studio"].waitForExistence(timeout: 3.0))

        tabBar.buttons["Settings"].tap()
        XCTAssertTrue(app.navigationBars["Settings"].waitForExistence(timeout: 3.0))

        tabBar.buttons["Live Studio"].tap()
    }
}
