#include "RL_config.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <cstring>
#include <arpa/inet.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace RLConfig
{
    bool HUMAN_CONTROL = false;
    bool PLAY_VS_HUMAN = false;
    bool CLOSE_ENCOUNTER_STARTS = true;
    bool EVALUATION_MODE = false;
}

namespace
{
    constexpr std::size_t MAX_IPC_MESSAGE_BYTES = 1024 * 1024;

    // TCP send() may only send part of a message.
    // Keep sending until all bytes have been transmitted.
    bool SendAll(int socketFd, const void* data, std::size_t length)
    {
        const char* bytes = static_cast<const char*>(data);

        while (length > 0)
        {
            const ssize_t sent = send(socketFd, bytes, length, MSG_NOSIGNAL);

            if (sent < 0 && errno == EINTR)
                continue;

            if (sent <= 0)
                return false;

            bytes += sent;
            length -= static_cast<std::size_t>(sent);
        }

        return true;
    }
}

// send_messsage
// Credit https://www.geeksforgeeks.org/cpp/socket-programming-in-cpp/
// Sends a message to localhost:9999 (for the python process to pick up)
int send_message(const char* msg) {
    // 1. Create server socket
    // AF_INET: IPv4 protocol,    SOCKET_STREAM: TCP socket
    int port =  RLConfig::PORT; 
    int clientSocket = socket(AF_INET, SOCK_STREAM, 0);
    if (clientSocket < 0) return -1;
    // std::cout << "Client socket = " << clientSocket << std::endl;
    // std::cout << "Message from client: " << std::endl;
    
    // 2. Define server address
    // htons() : converts port to network byte order
    sockaddr_in serverAddress;
    serverAddress.sin_family = AF_INET;  
    serverAddress.sin_port = htons(port);
    serverAddress.sin_addr.s_addr = inet_addr(RLConfig::IP_ADDR);

    // Make connection requiest
    int connectStatus= connect(clientSocket, (struct sockaddr*)&serverAddress, sizeof(serverAddress));
    if (connectStatus < 0)
    {
        close(clientSocket);
        return -1;
    }
    // std::cout << "Connect status:" << connectStatus << std::endl;

    // Send message
    // First send its length (4 bytes), then the complete message.
    if (!msg)
    {
        close(clientSocket);
        return -1;
    }

    const std::size_t messageLength = std::strlen(msg);

    if (messageLength == 0 || messageLength > MAX_IPC_MESSAGE_BYTES)
    {
        close(clientSocket);
        return -1;
    }

    const std::uint32_t networkLength = htonl(static_cast<std::uint32_t>(messageLength));

    if (!SendAll(clientSocket, &networkLength, sizeof(networkLength)) ||
        !SendAll(clientSocket, msg, messageLength))
    {
        close(clientSocket);
        return -1;
    }
    // Receive response
    char buf[1024] = { 0 };
    ssize_t received = recv(clientSocket, buf, sizeof(buf) - 1, 0);
    close(clientSocket);

    if (received <= 0)
        return -1;

    buf[received] = '\0';

    // Any reply confirms that Python is responding to our hello.
    if (std::strcmp(msg, "hello") == 0)
        return 0;

    // Convert string to integer
    try {
        int action = std::stoi(buf);
        return action;
    } catch (const std::exception& e) {
        return -1;
    }
}

