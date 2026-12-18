#import <Cocoa/Cocoa.h>
#import <CommonCrypto/CommonDigest.h>

static NSString * const QwenModelName = @"qwen2.5-coder-1.5b-instruct-q4_k_m.gguf";
static NSString * const QwenModelURL = @"https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf";
static NSString * const Lfm3ModelName = @"LFM3-1.7B-QAD-Q4_0.gguf";
static NSString * const Lfm3ModelURL = @"https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf";
static NSString * const Lfm3ModelSHA = @"43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452";

@interface Controller : NSObject <NSApplicationDelegate, NSURLSessionDownloadDelegate>
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) NSPopUpButton *modelSelector;
@property (nonatomic, strong) NSTextField *status;
@property (nonatomic, strong) NSTextField *detail;
@property (nonatomic, strong) NSProgressIndicator *progress;
@property (nonatomic, strong) NSButton *startButton;
@property (nonatomic, strong) NSButton *stopButton;
@property (nonatomic, strong) NSButton *downloadButton;
@property (nonatomic, strong) NSTask *server;
@property (nonatomic, strong) NSURLSession *session;
@property (nonatomic, strong) NSTimer *syncTimer;
@property BOOL modelReady;
@property BOOL downloading;
@property BOOL stoppingServer;
@end

@implementation Controller
- (BOOL)isLfm3Selected { return !self.modelSelector || self.modelSelector.indexOfSelectedItem == 0; }
- (NSString *)selectedModelTag { return [self isLfm3Selected] ? @"lfm3" : @"qwen2.5-coder:1.5b"; }
- (NSString *)selectedModelName { return [self isLfm3Selected] ? Lfm3ModelName : QwenModelName; }
- (NSString *)selectedModelURL { return [self isLfm3Selected] ? Lfm3ModelURL : QwenModelURL; }
- (NSString *)selectedModelLabel { return [self isLfm3Selected] ? @"Liquid AI LFM3 1.7B" : @"Qwen 2.5 Coder 1.5B"; }
- (NSString *)modelDirectory { return [NSHomeDirectory() stringByAppendingPathComponent:@".nanos/models"]; }
- (NSString *)modelPath { return [[self modelDirectory] stringByAppendingPathComponent:[self selectedModelName]]; }
- (NSTextField *)label:(NSString *)text y:(CGFloat)y size:(CGFloat)size bold:(BOOL)bold {
    NSTextField *field = [NSTextField labelWithString:text];
    field.frame = NSMakeRect(32, y, 456, 40);
    field.font = bold ? [NSFont boldSystemFontOfSize:size] : [NSFont systemFontOfSize:size];
    [self.window.contentView addSubview:field];
    return field;
}
- (NSButton *)button:(NSString *)title x:(CGFloat)x width:(CGFloat)width action:(SEL)action {
    NSButton *button = [NSButton buttonWithTitle:title target:self action:action];
    button.frame = NSMakeRect(x, 57, width, 32);
    button.bezelStyle = NSBezelStyleRounded;
    [self.window.contentView addSubview:button];
    return button;
}
- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 520, 330) styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable) backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"ALGO(m)";
    [self.window center];
    NSImage *logo = [NSImage imageNamed:@"ALGOm"];
    if (logo) {
        NSImageView *logoView = [[NSImageView alloc] initWithFrame:NSMakeRect(32, 260, 42, 42)];
        logoView.image = logo;
        logoView.imageScaling = NSImageScaleProportionallyUpOrDown;
        [self.window.contentView addSubview:logoView];
    }
    NSTextField *title = [self label:@"ALGO(m)" y:264 size:25 bold:YES];
    title.frame = NSMakeRect(logo ? 82 : 32, 264, 406, 40);
    NSTextField *subtitle = [self label:@"Your local AI model runner" y:234 size:13 bold:NO];
    subtitle.frame = NSMakeRect(logo ? 82 : 32, 234, 406, 40);
    subtitle.textColor = NSColor.secondaryLabelColor;
    self.modelSelector = [[NSPopUpButton alloc] initWithFrame:NSMakeRect(32, 206, 456, 26) pullsDown:NO];
    [self.modelSelector addItemsWithTitles:@[
        @"Liquid AI LFM3 1.7B (lfm3)",
        @"Qwen 2.5 Coder 1.5B (qwen2.5-coder:1.5b)"
    ]];
    self.modelSelector.target = self;
    self.modelSelector.action = @selector(modelChanged:);
    [self.window.contentView addSubview:self.modelSelector];
    self.status = [self label:@"Checking model..." y:164 size:16 bold:YES];
    self.detail = [self label:@"The model stays on this computer." y:126 size:12 bold:NO];
    self.detail.textColor = NSColor.secondaryLabelColor;
    self.detail.maximumNumberOfLines = 2;
    self.progress = [[NSProgressIndicator alloc] initWithFrame:NSMakeRect(32, 118, 456, 8)];
    self.progress.indeterminate = NO;
    self.progress.minValue = 0;
    self.progress.maxValue = 100;
    self.progress.hidden = YES;
    [self.window.contentView addSubview:self.progress];
    self.startButton = [self button:@"Start nanos" x:32 width:130 action:@selector(startServer:)];
    self.stopButton = [self button:@"Stop nanos" x:170 width:130 action:@selector(stopServer:)];
    self.downloadButton = [self button:@"Download model" x:308 width:160 action:@selector(downloadModel:)];
    NSTextField *footer = [self label:@"For the local ALGO(n) experiment: 127.0.0.1:11435" y:12 size:11 bold:NO];
    footer.textColor = NSColor.tertiaryLabelColor;
    [self updateButtons];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    [self checkModel];
    self.syncTimer = [NSTimer scheduledTimerWithTimeInterval:2.0 target:self selector:@selector(syncActiveModelFromBridge) userInfo:nil repeats:YES];
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender { return YES; }
- (void)applicationWillTerminate:(NSNotification *)notification {
    [self.syncTimer invalidate];
    [self.session invalidateAndCancel];
    if (self.server.isRunning) [self.server terminate];
}
- (void)updateButtons {
    self.modelSelector.enabled = !self.downloading;
    self.startButton.enabled = self.modelReady && !self.server && !self.downloading;
    self.stopButton.enabled = self.server != nil;
    self.downloadButton.enabled = !self.modelReady && !self.server && !self.downloading;
}
- (void)syncActiveModelFromBridge {
    if (self.downloading) return;
    NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:@"http://127.0.0.1:11435/api/tags"]];
    request.timeoutInterval = 1;
    [[NSURLSession.sharedSession dataTaskWithRequest:request completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        if (error || !data) return;
        NSDictionary *json = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![json isKindOfClass:[NSDictionary class]]) return;
        NSString *active = json[@"active_model"];
        if (![active isKindOfClass:[NSString class]]) return;
        NSInteger targetIndex = [active isEqualToString:@"lfm3"] ? 0 : 1;
        dispatch_async(dispatch_get_main_queue(), ^{
            if (self.downloading) return;
            if (self.modelSelector.indexOfSelectedItem != targetIndex) {
                [self.modelSelector selectItemAtIndex:targetIndex];
                if (self.server) {
                    self.detail.stringValue = [NSString stringWithFormat:@"Active model synced: %@ (127.0.0.1:11435)", active];
                } else {
                    [self checkModel];
                }
            }
        });
    }] resume];
}
- (void)pushSelectedModelToBridge {
    NSString *tag = [self selectedModelTag];
    NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:@"http://127.0.0.1:11435/api/model"]];
    request.HTTPMethod = @"POST";
    request.timeoutInterval = 2;
    [request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
    request.HTTPBody = [NSJSONSerialization dataWithJSONObject:@{@"model": tag} options:0 error:nil];
    [[NSURLSession.sharedSession dataTaskWithRequest:request completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        NSHTTPURLResponse *http = (NSHTTPURLResponse *)response;
        dispatch_async(dispatch_get_main_queue(), ^{
            if (!error && http.statusCode == 200) {
                self.status.stringValue = @"nanos is running";
                self.detail.stringValue = [NSString stringWithFormat:@"Active model: %@ (127.0.0.1:11435)", tag];
            } else {
                self.detail.stringValue = [NSString stringWithFormat:@"%@ is not downloaded yet. Stop nanos to download it.", [self selectedModelLabel]];
            }
        });
    }] resume];
}
- (void)modelChanged:(id)sender {
    if (self.downloading) return;
    if (self.server) {
        [self pushSelectedModelToBridge];
        return;
    }
    [self checkModel];
}
- (BOOL)verifyModel:(NSString *)path isLfm3:(BOOL)isLfm3 {
    NSInputStream *stream = [NSInputStream inputStreamWithFileAtPath:path];
    [stream open];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint8_t buffer[64 * 1024];
    NSInteger size;
    while ((size = [stream read:buffer maxLength:sizeof(buffer)]) > 0) CC_SHA256_Update(&ctx, buffer, (CC_LONG)size);
    [stream close];
    if (size < 0) return NO;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    NSMutableString *hex = [NSMutableString string];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) [hex appendFormat:@"%02x", digest[i]];
    if (isLfm3) return [hex isEqualToString:Lfm3ModelSHA];
    return [hex isEqualToString:@"cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046"] || [hex isEqualToString:@"29d8c98fa6b098e200069bfb88b9508dc3e85586d20cba59f8dda9a808165104"];
}
- (void)checkModel {
    self.modelReady = NO;
    [self updateButtons];
    BOOL isLfm3 = [self isLfm3Selected];
    NSString *label = [self selectedModelLabel];
    NSString *path = [self modelPath];
    if (![[NSFileManager defaultManager] fileExistsAtPath:path]) {
        self.status.stringValue = @"Model not installed";
        self.detail.stringValue = [NSString stringWithFormat:@"Download %@ once to use nanos.", label];
        [self updateButtons];
        return;
    }
    self.status.stringValue = @"Checking model...";
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        BOOL verified = [self verifyModel:path isLfm3:isLfm3];
        dispatch_async(dispatch_get_main_queue(), ^{
            self.modelReady = verified;
            self.status.stringValue = verified ? @"Ready to start" : @"Model verification failed";
            self.detail.stringValue = verified
                ? [NSString stringWithFormat:@"%@ is installed locally.", label]
                : @"Remove the invalid model file before downloading again.";
            [self updateButtons];
        });
    });
}
- (void)downloadFailed:(NSError *)error {
    self.downloading = NO;
    self.progress.hidden = YES;
    self.status.stringValue = @"Model download failed";
    self.detail.stringValue = error.localizedDescription ?: @"Please try again.";
    [self updateButtons];
}
- (void)downloadModel:(id)sender {
    if (self.downloading || self.server) return;
    NSError *error = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:[self modelDirectory] withIntermediateDirectories:YES attributes:nil error:&error]) { [self downloadFailed:error]; return; }
    if ([[NSFileManager defaultManager] fileExistsAtPath:[self modelPath]]) { [self checkModel]; return; }
    self.downloading = YES;
    self.progress.doubleValue = 0;
    self.progress.hidden = NO;
    self.status.stringValue = @"Downloading model...";
    self.detail.stringValue = [NSString stringWithFormat:@"%@ is about 1.1 GB.", [self selectedModelLabel]];
    [self updateButtons];
    self.session = [NSURLSession sessionWithConfiguration:NSURLSessionConfiguration.defaultSessionConfiguration delegate:self delegateQueue:nil];
    [[self.session downloadTaskWithURL:[NSURL URLWithString:[self selectedModelURL]]] resume];
}
- (void)URLSession:(NSURLSession *)session downloadTask:(NSURLSessionDownloadTask *)task didWriteData:(int64_t)bytesWritten totalBytesWritten:(int64_t)written totalBytesExpectedToWrite:(int64_t)expected {
    if (expected <= 0) return;
    double percent = (double)written * 100.0 / (double)expected;
    dispatch_async(dispatch_get_main_queue(), ^{ self.progress.doubleValue = percent; self.detail.stringValue = [NSString stringWithFormat:@"Downloaded %.0f%%", percent]; });
}
- (void)URLSession:(NSURLSession *)session downloadTask:(NSURLSessionDownloadTask *)task didFinishDownloadingToURL:(NSURL *)location {
    NSString *temporary = [[self modelDirectory] stringByAppendingPathComponent:[NSString stringWithFormat:@".download-%@.part", NSUUID.UUID.UUIDString]];
    NSError *error = nil;
    NSHTTPURLResponse *response = (NSHTTPURLResponse *)task.response;
    if (response.statusCode != 200) error = [NSError errorWithDomain:@"ALGOm" code:1 userInfo:@{NSLocalizedDescriptionKey:@"Model download failed."}];
    else if (![[NSFileManager defaultManager] moveItemAtPath:location.path toPath:temporary error:&error]) {}
    if (!error) {
        dispatch_async(dispatch_get_main_queue(), ^{ self.status.stringValue = @"Verifying model..."; self.progress.hidden = YES; });
        if (![self verifyModel:temporary isLfm3:[self isLfm3Selected]]) error = [NSError errorWithDomain:@"ALGOm" code:2 userInfo:@{NSLocalizedDescriptionKey:@"The model did not pass verification."}];
        else [[NSFileManager defaultManager] moveItemAtPath:temporary toPath:[self modelPath] error:&error];
    }
    if (error) {
        [[NSFileManager defaultManager] removeItemAtPath:temporary error:nil];
        dispatch_async(dispatch_get_main_queue(), ^{ [self downloadFailed:error]; });
    } else dispatch_async(dispatch_get_main_queue(), ^{ self.downloading = NO; [self checkModel]; });
}
- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task didCompleteWithError:(NSError *)error {
    if (error) dispatch_async(dispatch_get_main_queue(), ^{ [self downloadFailed:error]; });
}
- (void)startServer:(id)sender {
    if (!self.modelReady || self.server) return;
    self.startButton.enabled = NO;
    self.status.stringValue = @"Starting nanos...";
    self.detail.stringValue = @"Checking local port 11435.";
    NSMutableURLRequest *request = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:@"http://127.0.0.1:11435/api/tags"]];
    request.timeoutInterval = 1;
    [[NSURLSession.sharedSession dataTaskWithRequest:request completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        dispatch_async(dispatch_get_main_queue(), ^{
            if (response) {
                self.status.stringValue = @"Port 11435 is already in use";
                self.detail.stringValue = @"Stop the other local service before starting nanos.";
                [self updateButtons];
                return;
            }
            NSTask *process = [[NSTask alloc] init];
            process.executableURL = [[NSBundle mainBundle] URLForResource:@"algo-nanos-bridge" withExtension:nil];
            process.arguments = @[[self modelPath]];
            process.standardOutput = [NSFileHandle fileHandleWithNullDevice];
            process.standardError = [NSFileHandle fileHandleWithNullDevice];
            __weak Controller *weakSelf = self;
            process.terminationHandler = ^(NSTask *ended) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    Controller *strongSelf = weakSelf;
                    if (!strongSelf || strongSelf.server != ended) return;
                    strongSelf.server = nil;
                    BOOL expected = strongSelf.stoppingServer || ended.terminationStatus == 0;
                    strongSelf.stoppingServer = NO;
                    strongSelf.status.stringValue = expected ? @"nanos stopped" : @"nanos stopped unexpectedly";
                    strongSelf.detail.stringValue = @"The local server is off.";
                    [strongSelf updateButtons];
                });
            };
            NSError *launchError = nil;
            if ([process launchAndReturnError:&launchError]) {
                self.server = process;
                self.status.stringValue = @"nanos is running";
                self.detail.stringValue = @"Connect ALGO(n) to 127.0.0.1:11435.";
            } else {
                self.status.stringValue = @"Could not start nanos";
                self.detail.stringValue = launchError.localizedDescription;
            }
            [self updateButtons];
        });
    }] resume];
}
- (void)stopServer:(id)sender {
    if (!self.server) return;
    self.stoppingServer = YES;
    self.status.stringValue = @"Stopping nanos...";
    self.stopButton.enabled = NO;
    if (self.server.isRunning) [self.server terminate];
}
@end

int main(void) {
    @autoreleasepool {
        NSApplication *app = NSApplication.sharedApplication;
        __attribute__((objc_precise_lifetime)) Controller *controller = [[Controller alloc] init];
        app.delegate = controller;
        [app run];
    }
    return 0;
}
